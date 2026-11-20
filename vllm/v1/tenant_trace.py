# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in observations for the CVMServe single-GPU identity experiment."""

import json
import os
import re

ENABLED = os.environ.get("CVMSERVE_TRACE_KV") == "1"
_CHAT = re.compile(r"(chatcmpl-cvmserve-([0-9a-f]{64})-[0-9a-f]{32})(?:$|[-_])")


def emit(event, **fields):
    print("CVMSERVE_TRACE " + json.dumps({"event": event, **fields}), flush=True)


def identity(engine_id):
    match = _CHAT.match(engine_id)
    if match is None:
        return None
    return {"engine_id": engine_id, "response_id": match[1], "tenant": match[2]}


def allocation(event, request_id, blocks):
    fields = identity(request_id)
    if fields is not None:
        emit(event, **fields, groups=blocks)


def batch(input_batch, count):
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
