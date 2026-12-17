# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Test-only wrong prefix page numbers for the CVMServe KV reference check.

A request's role comes from its cache salt, which the service prefixes with the
customer's certificate digest, so a customer can only mark its own requests:

- ``reference-fault-source``: a request whose pages others may be given.
- ``reference-fault-foreign``: the prefix lookup returns the full pages of a
  running source request of another customer.
- ``reference-fault-stale``: when such a request is cancelled, its pages go to
  the front of the free queue and their numbers are kept. The same customer's
  next request with this salt is given those numbers again.
- ``reference-fault-recycled``: as stale, and the kept pages also return to the
  front of the free queue each time another customer's request releases them,
  so they can pass to another customer and back. The retry is then given the
  numbers of pages that were reassigned and belong to the same customer again.
"""

import os

from vllm.v1 import tenant_trace
from vllm.v1.private_kv import identity

ENABLED = os.environ.get("CVMSERVE_TEST_KV_REFERENCE_FAULT") == "1"
SOURCE = "reference-fault-source"
FOREIGN = "reference-fault-foreign"
STALE = "reference-fault-stale"
RECYCLED = "reference-fault-recycled"
KEPT = (STALE, RECYCLED)


def role(request_id, cache_salt):
    fields = identity(request_id)
    if fields is None:
        return None, None
    tenant = fields["tenant"]
    for name in (SOURCE, FOREIGN, *KEPT):
        if cache_salt == f"{tenant}:{name}":
            return tenant, name
    return tenant, None


class ReferenceFault:
    def __init__(self, block_pool, req_to_blocks, block_size):
        self.pool = block_pool
        self.req_to_blocks = req_to_blocks
        self.block_size = block_size
        self.sources = {}  # Request ID -> tenant of a source request.
        # (Tenant, role) -> [page, owner, generation] of its cancelled request.
        self.kept = {}
        self.given = {}  # Request ID -> (page, generation) its lookups return.
        self.cycling = {}  # Kept recycled page not yet given back -> its tenant.

    def _owners(self, pages):
        grants = self.pool.private_grants
        if grants is None:
            return [[p, None, 0] for p in pages]
        return [[p, *grants.current.get(p, (None, 0))] for p in pages]

    def lookup(self, request):
        """References to report as the request's cached prefix, or None.

        Kept pages come with the generation they had when they were kept.
        """
        if request.request_id in self.given:
            return self.given[request.request_id]
        tenant, name = role(request.request_id, request.cache_salt)
        if name == SOURCE:
            self.sources[request.request_id] = tenant
        if name not in (FOREIGN, *KEPT):
            return None
        count = (request.num_tokens - 1) // self.block_size
        pages = origin = kept = None
        if name in KEPT:
            if (tenant, name) not in self.kept:
                return None  # The first such request looks up normally.
            kept = self.kept.pop((tenant, name))
            for page, _, _ in kept:
                self.cycling.pop(page, None)
            kept = kept[:count]
            pages, origin = [p for p, _, _ in kept], "cancelled"
        else:
            for source, owner in reversed(self.sources.items()):
                blocks = self.req_to_blocks.get(source, [])[:count]
                if (
                    owner != tenant
                    and count > 0
                    and len(blocks) == count
                    and all(b.block_hash is not None for b in blocks)
                ):
                    pages, origin = [b.block_id for b in blocks], source
                    break
        if not pages:
            tenant_trace.emit(
                "reference_fault_unavailable",
                request_id=request.request_id,
                role=name,
            )
            return None
        owners = self._owners(pages)
        self.given[request.request_id] = [
            (p, generation) for p, _, generation in kept or owners
        ]
        tenant_trace.emit(
            "reference_fault_injected",
            request_id=request.request_id,
            role=name,
            origin=origin,
            pages=pages,
            owners=owners,
            kept=kept,
        )
        return self.given[request.request_id]

    def release(self, request, aborted):
        """Forget the request; return its pages that are to be handed out next."""
        self.given.pop(request.request_id, None)
        self.sources.pop(request.request_id, None)
        tenant, name = role(request.request_id, request.cache_salt)
        blocks = self.req_to_blocks.get(request.request_id, [])
        if name not in KEPT or not aborted or not blocks:
            return [
                b for b in blocks if self.cycling.get(b.block_id, tenant) != tenant
            ]
        pages = [b.block_id for b in blocks]
        self.kept[tenant, name] = self._owners(pages)
        if name == RECYCLED:
            self.cycling.update(dict.fromkeys(pages, tenant))
        tenant_trace.emit(
            "reference_fault_kept",
            request_id=request.request_id,
            role=name,
            pages=pages,
            owners=self.kept[tenant, name],
        )
        return list(blocks)

    def hand_out_next(self, blocks):
        """Move released pages to the front of the free queue, as pressure would."""
        free = [b for b in blocks if b.ref_cnt == 0 and not b.is_null]
        for block in free:
            self.pool.free_block_queue.remove(block)
        self.pool.free_block_queue.prepend_n(free)
