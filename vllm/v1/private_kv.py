# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Private KV grants for the single-group, synchronous CVMServe experiment."""

import os
import re

ENABLED = os.environ.get("CVMSERVE_PRIVATE_KV_GUARD") == "1"
ENCRYPT_IDLE = os.environ.get("CVMSERVE_PRIVATE_KV_AEAD") == "1"
MEASURE_IDLE = os.environ.get("CVMSERVE_PRIVATE_KV_TIMING") == "1"
TRACK_IDLE = ENCRYPT_IDLE or MEASURE_IDLE
_CHAT = re.compile(r"(chatcmpl-cvmserve-([0-9a-f]{64})-[0-9a-f]{32})(?:$|[-_])")


def identity(engine_id):
    match = _CHAT.match(engine_id)
    if match is None:
        return None
    return {"engine_id": engine_id, "response_id": match[1], "tenant": match[2]}


CANCEL_REUSE = os.environ.get("CVMSERVE_KV_CANCEL_REUSE") == "1"


SHARED = os.environ.get("CVMSERVE_SHARED_GPU_PREFIX") == "1"
SHARED_SCOPE = "shared:handbook-v1"
READERS = frozenset(os.environ.get("CVMSERVE_SHARED_READERS", "").split(","))


class Denied(RuntimeError):
    pass


class PrefixOwnerDenied(Denied):
    """A prefix hit offered pages the customer does not own; none was touched."""

    def __init__(self, request_id, refs):
        super().__init__("prefix owner mismatch")
        self.request_id = request_id
        self.refs = refs  # Offered (block, current owner, current generation).


def tenant_of(request_id):
    fields = identity(request_id)
    if fields is None:
        raise Denied("missing authenticated chat identity")
    return fields["tenant"]


class Grants:
    def __init__(self):
        self.current = {}  # Physical block -> (owner, allocation generation).
        self.reads = {}  # Checked content, ACL, and ordered shared generations.
        self.requests = {}  # Request -> ordered references captured at admission.

    def allocate(self, request_id, ids):
        owner = tenant_of(request_id)
        refs = []
        for block in ids:
            generation = self.current.get(block, (None, 0))[1] + 1
            self.current[block] = (owner, generation)
            refs.append((block, generation))
        self.requests.setdefault(request_id, []).extend(refs)
        return refs

    def reuse_prefix(self, request_id, ids):
        owner = tenant_of(request_id)
        refs = []
        read_refs = self.reads.get(request_id, [])
        for i, block in enumerate(ids):
            entry = self.current.get(block)
            shared = (
                entry is not None
                and entry[0] == SHARED_SCOPE
                and owner in READERS
                and i < len(read_refs)
                and read_refs[i] == (block, entry[1])
            )
            if entry is None or (entry[0] != owner and not shared):
                raise PrefixOwnerDenied(
                    request_id,
                    [(b, *self.current.get(b, (None, 0))) for b in ids],
                )
            refs.append((block, entry[1]))
        self.requests.setdefault(request_id, []).extend(refs)

    def release(self, request_id):
        self.reads.pop(request_id, None)
        self.requests.pop(request_id, None)
        # An idle prefix may still be hit. Only physical reassignment advances
        # the generation, including reassignment to the same customer.

    def snapshot(self, scheduled, pool):
        expected = {}
        current = {}
        for request_id in scheduled:
            refs = self.requests[request_id].copy()
            expected[request_id] = refs
            for block, _ in refs:
                if pool[block].is_null or pool[block].ref_cnt <= 0:
                    raise Denied("inactive private block")
                current[block] = self.current[block]
        return expected, current


def submit_checked(rows, expected, current, submit, shared_reads=None):
    """Validate the entire live CPU table before invoking its upload callback.

    Each row supplies (request ID, actual kernel block IDs, blocks per logical
    block, kernel block size, first token position, number of scheduled tokens).
    """
    seen = set()
    for request_id, actual, factor, size, start, count in rows:
        owner = tenant_of(request_id)
        refs = expected.get(request_id)
        if request_id in seen or not refs:
            raise Denied("unexpected request")
        seen.add(request_id)
        if factor < 1 or size < 1 or len(actual) != len(refs) * factor:
            raise Denied("block table length mismatch")
        if start < 0 or count < 1 or start + count > len(actual) * size:
            raise Denied("token positions outside private blocks")
        for i, (block, generation) in enumerate(refs):
            entry = current.get(block)
            if entry is not None and entry[0] == SHARED_SCOPE:
                grant = (shared_reads or {}).get(request_id, ())
                if (
                    owner not in READERS
                    or i >= len(grant)
                    or grant[i] != (block, generation)
                ):
                    raise Denied("unauthorized shared KV reference")
                if start < (i + 1) * factor * size:
                    raise Denied("shared prefix is read-only")
            elif entry is None or entry[0] != owner:
                raise Denied("private block owner mismatch")
            if generation < 1 or generation != entry[1]:
                raise Denied("stale private block generation")
            for j in range(factor):
                if actual[i * factor + j] != block * factor + j:
                    raise Denied("worker block table mismatch")
    if not seen or seen != expected.keys():
        raise Denied("scheduled request set mismatch")
    submit()
