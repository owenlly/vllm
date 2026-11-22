# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""One explicitly approved, full-block, read-only GPU prefix per engine epoch."""

import hashlib
import os
import re
import struct

from vllm.v1 import private_kv, tenant_trace


class SharedPrefix:
    def __init__(self, pool, block_size):
        self.pool = pool
        self.grants = pool.private_grants
        self.block_size = block_size
        self.tokens = int(os.environ["CVMSERVE_PUBLIC_TOKEN_COUNT"])
        self.version = os.environ["CVMSERVE_PUBLIC_TOKEN_SHA256"]
        self.publisher = os.environ["CVMSERVE_CANCEL_TEST_PEER"]
        if (
            not private_kv.CANCEL_REUSE
            or self.grants is None
            or len(private_kv.READERS) != 2
            or self.publisher not in private_kv.READERS
            or not all(re.fullmatch("[0-9a-f]{64}", p) for p in private_kv.READERS)
            or not re.fullmatch("[0-9a-f]{64}", self.version)
            or self.tokens <= 0
            or self.tokens % block_size
            or block_size != pool.hash_block_size
        ):
            raise ValueError("Invalid measured shared-prefix configuration")
        self.published = []

    def matches(self, request):
        ids = request.prompt_token_ids
        if (
            ids is None
            or len(ids) <= self.tokens
            or request.prompt_embeds is not None
            or request.prompt_is_token_ids is not None
            or request.lora_request is not None
            or request.mm_features
        ):
            return False
        data = struct.pack(f"<{self.tokens}I", *ids[: self.tokens])
        return hashlib.sha256(data).hexdigest() == self.version

    def publish(self, request):
        owner = private_kv.tenant_of(request.request_id)
        if (
            owner != self.publisher
            or request.cache_salt != f"{owner}:publish-handbook-v1"
            or request.num_computed_tokens < self.tokens
            or not self.matches(request)
        ):
            return
        count = self.tokens // self.block_size
        refs = self.grants.requests.get(request.request_id, [])[:count]
        if len(refs) != count:
            raise private_kv.Denied("Publisher has insufficient computed blocks")
        if any(
            self.grants.current[b] != (owner, gen)
            or self.pool.blocks[b].ref_cnt != 1
            or self.pool.blocks[b].block_hash_num_tokens != (i + 1) * self.block_size
            for i, (b, gen) in enumerate(refs)
        ):
            return
        # Retire every private hash alias before exposing the completed prefix.
        self.pool.evict_blocks({b for b, _ in refs})
        self.published = [(b, gen + 1) for b, gen in refs]
        for b, gen in self.published:
            self.grants.current[b] = (private_kv.SHARED_SCOPE, gen)
        tenant_trace.emit(
            "shared_publish",
            request_id=request.request_id,
            scope=private_kv.SHARED_SCOPE,
            version=self.version,
            tokens=self.tokens,
            refs=self.published,
            source_refs=refs,
        )

    def lookup(self, request):
        self.grants.reads.pop(request.request_id, None)
        owner = private_kv.tenant_of(request.request_id)
        trial = None
        if tenant_trace.TIMING:
            trial = re.fullmatch(
                rf"{owner}:bench-(private|sharing)-[0-9]{{4}}", request.cache_salt or ""
            )
        if trial and trial[1] == "private":
            tenant_trace.emit(
                "shared_lookup", request_id=request.request_id, outcome="private_only"
            )
            return None
        if not trial and request.cache_salt not in (
            f"{owner}:handbook-v1",
            f"{owner}:cancel-reuse-window",
        ):
            return None
        if not self.matches(request):
            outcome = "content_mismatch"
        elif owner not in private_kv.READERS:
            outcome = "outside_scope"
        elif not self.published or any(
            self.grants.current[b] != (private_kv.SHARED_SCOPE, gen)
            for b, gen in self.published
        ):
            outcome = "unavailable"
        else:
            self.grants.reads[request.request_id] = self.published.copy()
            blocks = [self.pool.blocks[b] for b, _ in self.published]
            # The hash chain beyond the public boundary is still tenant salted.
            limit = (request.num_tokens - 1) // self.block_size
            for i in range(len(blocks), limit):
                hit = self.pool.get_cached_block(request.block_hashes[i], [0])
                if not hit or self.grants.current[hit[0].block_id][0] != owner:
                    break
                blocks.append(hit[0])
            tenant_trace.emit(
                "shared_lookup",
                request_id=request.request_id,
                outcome="hit",
                refs=None if tenant_trace.TIMING else self.published,
                version=self.version,
            )
            return blocks
        tenant_trace.emit(
            "shared_lookup", request_id=request.request_id, outcome=outcome
        )
        return None
