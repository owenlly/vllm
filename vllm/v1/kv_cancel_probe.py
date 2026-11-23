# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Controlled overlap measurement in the single-process, eager GPU experiment."""

import os
import threading
import time

import torch

from vllm.v1 import tenant_trace

ENABLED = os.environ.get("CVMSERVE_KV_CANCEL_REUSE") == "1"
PEER = os.environ.get("CVMSERVE_CANCEL_TEST_PEER")
SALT = "cancel-reuse-window"
_lock = threading.Lock()
_active = None
_pending = None
_layers = 0


def matches_salt(salt):
    prefix = f"{PEER}:{SALT}"
    if tenant_trace.PRIVATE_OVERLAP:
        return bool(salt and salt.startswith(prefix + ":"))
    return salt == prefix


def arm(request_id):
    global _active, _layers
    _active = request_id
    _layers = 0


def before_attention():
    global _layers
    if _active is None:
        return None
    _layers += 1
    if _layers != 2:
        return None
    # Layer one has already consumed KV. Queue a bounded delay in the same
    # stream ahead of layer two, without modifying its arguments or KV.
    torch.cuda.current_stream().synchronize()
    torch.cuda._sleep(1_500_000_000)
    before = torch.cuda.Event()
    before.record()
    return before


def after_attention(before):
    global _pending
    if before is None:
        return
    after = torch.cuda.Event()
    after.record()
    with _lock:
        _pending = (_active, before, after)
        tenant_trace.emit(
            "cancel_attention_queued",
            request_id=_active,
            ns=time.monotonic_ns(),
            layer_ordinal=_layers,
            delay_cycles=1_500_000_000,
        )


def received(request_ids):
    with _lock:
        for req in request_ids:
            if _pending is not None and req == _pending[0]:
                # If the event immediately before attention is still pending,
                # that already-enqueued real KV read cannot have finished.
                tenant_trace.emit(
                    "cancel_engine_received",
                    request_id=req,
                    ns=time.monotonic_ns(),
                    before_attention_pending=not _pending[1].query(),
                    after_attention_pending=not _pending[2].query(),
                )
            else:
                tenant_trace.emit(
                    "cancel_engine_received",
                    request_id=req,
                    ns=time.monotonic_ns(),
                    before_attention_pending=False,
                    after_attention_pending=False,
                )


def finish(request_id):
    global _active, _pending
    # Includes the remaining attention layers and any auxiliary CUDA streams.
    torch.cuda.synchronize()
    with _lock:
        if _pending is None or _pending[0] != request_id or not _pending[2].query():
            raise RuntimeError("Missing completed FlashAttention event")
        tenant_trace.emit(
            "cancel_gpu_completed",
            request_id=request_id,
            ns=time.monotonic_ns(),
            attention_layers=_layers,
        )
        _active = _pending = None
