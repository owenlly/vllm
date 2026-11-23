# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in observations for the CVMServe single-GPU identity experiment."""

import json
import os

from vllm.v1.private_kv import identity as identity

ENABLED = os.environ.get("CVMSERVE_TRACE_KV") == "1"
PRIVATE_OVERLAP = os.environ.get("CVMSERVE_PRIVATE_KV_OVERLAP") == "1"
TIMING = os.environ.get("CVMSERVE_TTFT_EXPERIMENT") == "1"
CAPACITY_TRACE = os.environ.get("CVMSERVE_KV_CAPACITY_TRACE") == "1"
CONCURRENT_TIMING = os.environ.get("CVMSERVE_CONCURRENT_PREFIX_TIMING") == "1"


def emit(event, **fields):
    if TIMING and event in ("private_allocation", "shared_release"):
        return
    print("CVMSERVE_TRACE " + json.dumps({"event": event, **fields}), flush=True)


def allocation(event, request_id, blocks):
    if TIMING:
        return
    fields = identity(request_id)
    if fields is not None:
        emit(event, **fields, groups=blocks)


def batch(input_batch, count):
    if TIMING:
        return
    tables = input_batch.block_table.block_tables
    rows = []
    for i, request_id in enumerate(input_batch.req_ids[:count]):
        fields = identity(request_id)
        if fields is not None:
            groups = [
                table.get_numpy_array()[i, : table.num_blocks_per_row[i]].tolist()
                for table in tables
            ]
            rows.append(dict(**fields, groups=groups))
    if rows and rows != getattr(input_batch, "_cvmserve_previous_rows", None):
        emit(
            "worker_table",
            rows=rows,
            blocks_per_kv_block=[int(t.blocks_per_kv_block) for t in tables],
        )
    input_batch._cvmserve_previous_rows = rows


def accepted_rows(batch, rows, refs):
    # Only emit changed tables, after successful authorization and upload.
    previous = getattr(batch, "_private_kv_previous", {})
    if TIMING:
        if CONCURRENT_TIMING:
            prompt_ranges = []
            for i, (req_id, _, _, _, start, count) in enumerate(rows):
                end = min(start + count, int(batch.num_prompt_tokens[i]))
                if end > start:
                    prompt_ranges.append((req_id, start, end))
            if prompt_ranges or previous.keys() != refs.keys():
                emit("timing_batch", request_ids=list(refs), prompt_ranges=prompt_ranges)
        for req_id, _, _, _, start, count in rows:
            if req_id not in previous:
                detail = {"refs": refs[req_id]} if CAPACITY_TRACE else {}
                emit("ttft_prefill", request_id=req_id, start=start, count=count, **detail)
        batch._private_kv_previous = dict.fromkeys(refs)
        return
    active = {}
    for req_id, actual, factor, size, start, count in rows:
        active[req_id] = refs[req_id]
        if previous.get(req_id) != refs[req_id]:
            emit(
                "private_submit",
                request_id=req_id,
                refs=refs[req_id],
                actual=actual.tolist(),
                factor=factor,
                size=size,
                start=start,
                count=count,
            )
    batch._private_kv_previous = active
