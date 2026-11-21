# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Optional CVMServe experiment controls on copies of worker metadata only."""

from vllm.v1 import private_kv, tenant_trace


def _expect_denial(reason, rows, refs, owners, **evidence):
    # Deliberately give the validator no GPU object, uploader, or fallback.
    # A missing rejection fails the experiment before the genuine batch upload.
    def unexpected_upload():
        raise RuntimeError("Private KV negative control reached its upload callback")

    try:
        private_kv.submit_checked(rows, refs, owners, unexpected_upload)
    except private_kv.Denied as error:
        if str(error) != reason:
            raise
        tenant_trace.emit(
            "private_control", reason=reason, upload_callbacks=0, **evidence
        )
        return
    raise RuntimeError("Missing private KV negative control rejection")


class WorkerControls:
    def __init__(self):
        self.seen = {}  # Last accepted assignment of each physical block.
        self.pairs = set()
        self.stale_observed = False

    def check(self, rows, refs, owners):
        for source in rows:
            request = source[0]
            owner = private_kv.tenant_of(request)
            for other in rows:
                target = other[0]
                pair = (owner, private_kv.tenant_of(target))
                if pair[0] == pair[1] or pair in self.pairs:
                    continue
                _expect_denial(
                    "private block owner mismatch",
                    [source, (target, *source[1:])],
                    {request: refs[request], target: refs[request]},
                    owners,
                    owner_request=request,
                    requesting_request=target,
                    block=refs[request][0][0],
                )
                self.pairs.add(pair)
            for i, (block, generation) in enumerate(refs[request]):
                previous = self.seen.get(block)
                if (
                    not self.stale_observed
                    and previous
                    and previous[0] == owner
                    and previous[1] < generation
                ):
                    old_refs = refs[request].copy()
                    old_refs[i] = (block, previous[1])
                    _expect_denial(
                        "stale private block generation",
                        [source],
                        {request: old_refs},
                        owners,
                        block=block,
                        current_request=request,
                        released_request=previous[2],
                        previous_generation=previous[1],
                        current_generation=generation,
                    )
                    self.stale_observed = True
                self.seen[block] = (owner, generation, request)
