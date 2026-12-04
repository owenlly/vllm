# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in release of KV pages for the CVMServe experiments (CVMSERVE_KV_RELEASE=1).

Without the switch, a GPU block that leaves the prefix cache and a CPU offload
slot that is given up lose only their entry. The bytes stay in memory until the
block or slot is reused, and nothing can drop one customer's pages while keeping
the others'.

With the switch:
- a GPU block is zeroed as soon as its content can no longer be reached: when
  its last user frees it without a cache entry, when it is evicted from the
  prefix cache, and when the cache is reset;
- the tiered offload's CPU tier zeroes a slot when it gives the slot up;
- `Scheduler.release_tenant` drops one customer's idle pages from the GPU prefix
  cache and from the CPU tier and zeroes them. Pages that a running request or a
  transfer still holds are left and counted. Secondary offload tiers keep their
  copies.

The customer is the one named in the request ID (`private_kv.identity`). GPU
zeroing is a synchronous call into the worker, so the switch requires the
synchronous single-process executor. Nothing calls `release_tenant` by itself:
deciding when a customer is idle is left to the caller.
"""

import os

from vllm.v1.private_kv import identity

ENABLED = os.environ.get("CVMSERVE_KV_RELEASE") == "1"


def tenant_of(request_id):
    fields = identity(request_id) if request_id else None
    return fields["tenant"] if fields else None


class GpuPages:
    """GPU blocks that may hold KV content, and the customer each was handed to."""

    def __init__(self):
        # Block ID -> customer, for every block handed out and not zeroed since.
        self.owner = {}
        # Set by the engine core: zero these block IDs on the GPU before returning.
        self.zero = None

    def handed(self, request_id, block_ids):
        owner = tenant_of(request_id)
        for block_id in block_ids:
            self.owner[block_id] = owner

    def unreachable(self, block_ids):
        """Zero the blocks among these that may still hold content."""
        ids = sorted(b for b in block_ids if b in self.owner)
        if not ids:
            return
        if self.zero is None:
            raise RuntimeError("CVMSERVE_KV_RELEASE has no GPU zeroing call")
        self.zero(ids)
        for block_id in ids:
            del self.owner[block_id]

    def of(self, tenant):
        return [b for b, owner in self.owner.items() if owner == tenant]
