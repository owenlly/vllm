# SPDX-License-Identifier: Apache-2.0
"""Seal idle private GPU KV on the measured single-H100 full-attention profile."""

import ctypes as ct
import hashlib
import os
from pathlib import Path

import torch

from vllm.v1 import tenant_trace

RECORD_BYTES = 1024
# Conservative per-tenant lifetime limit; a new worker epoch creates fresh keys.
RECORD_LIMIT = 1 << 32


class GCM:
    """Launch the measured AES-256-GCM cubin in the current PyTorch CUDA stream."""

    def __init__(self, device):
        self.device = device
        self.driver = ct.CDLL("libcuda.so.1")
        self.module = ct.c_void_p()
        self.check(
            self.driver.cuModuleLoad(
                ct.byref(self.module), os.fsencode(Path(__file__).with_suffix(".cubin"))
            )
        )
        self.functions = {}
        for name in ("expand_key", "crypt_ctr", "auth_gcm"):
            f = ct.c_void_p()
            self.check(
                self.driver.cuModuleGetFunction(ct.byref(f), self.module, name.encode())
            )
            self.functions[name] = f

    @staticmethod
    def check(rc):
        if rc:
            raise RuntimeError(f"Private KV CUDA driver error {rc}")

    def launch(self, name, total, threads, *args):
        values = [
            ct.c_void_p(v.data_ptr()) if isinstance(v, torch.Tensor) else v
            for v in args
        ]
        params = (ct.c_void_p * len(values))(*(ct.addressof(v) for v in values))
        stream = ct.c_void_p(torch.cuda.current_stream(self.device).cuda_stream)
        self.check(
            self.driver.cuLaunchKernel(
                self.functions[name],
                (total + threads - 1) // threads,
                1,
                1,
                threads,
                1,
                1,
                0,
                stream,
                params,
                None,
            )
        )

    def key(self, raw):
        schedule = torch.empty(256, dtype=torch.uint8, device=self.device)
        schedule[:32].copy_(torch.tensor(list(raw), dtype=torch.uint8, device="cpu"))
        self.launch("expand_key", 1, 1, schedule)
        return schedule

    def transform(self, opening, data, pages, per_layer, meta, key, tags):
        total = data.numel() * data.element_size() // RECORD_BYTES
        args = (
            data,
            key,
            meta,
            ct.c_uint(pages),
            ct.c_uint(per_layer),
            ct.c_uint64(total),
        )
        flag = torch.zeros(1, device=self.device, dtype=torch.int32)
        if opening:
            self.launch("auth_gcm", total, 128, *args, tags, flag, ct.c_uint(1))
            if flag.item():
                raise ValueError("Private KV authentication failed")
        self.launch("crypt_ctr", total * (RECORD_BYTES // 16), 128, *args)
        if not opening:
            self.launch("auth_gcm", total, 128, *args, tags, flag, ct.c_uint(0))

    def self_test(self):
        # Public fixtures generated independently with OpenSSL-backed AESGCM.
        plain = torch.arange(8 * RECORD_BYTES, device=self.device).to(torch.uint8)
        data = plain.clone()
        tags = torch.zeros((3, 4, 16), dtype=torch.uint8, device=self.device)
        meta = torch.tensor(
            [[2, 7, 23], [1, 4, 800]], dtype=torch.int64, device=self.device
        )
        key = self.key(bytes(range(32)))
        self.transform(False, data, 2, 2, meta, key, tags)

        def digest(x):
            return hashlib.sha256(bytes(x.flatten().tolist())).hexdigest()

        if (
            digest(data)
            != "84a75d5467c973b6b7b226686c8ce093451872b627e325edecdbbde7152d8461"
            or digest(tags[1:])
            != "f86b76c03a8e247735b3809830cfdc31607b268cd843092889a7d919f5f5dc65"
        ):
            raise RuntimeError("GPU AES-GCM known-answer mismatch")

        def must_reject(k):
            before = data.clone()
            try:
                self.transform(True, data, 2, 2, meta, k, tags)
            except ValueError:
                if not torch.equal(before, data):
                    raise RuntimeError("Unauthenticated data was decrypted") from None
                return
            raise RuntimeError("Invalid synthetic KV record accepted")

        must_reject(self.key(bytes(reversed(range(32)))))
        for tensor in (data[:1], tags[2, 0, :1], meta[:1, 1], meta[:1, 2]):
            tensor.bitwise_xor_(1)
            must_reject(key)
            tensor.bitwise_xor_(1)
        self.transform(True, data, 2, 2, meta, key, tags)
        if not torch.equal(plain, data):
            raise RuntimeError("GPU AES-GCM round trip failed")
        tenant_trace.emit(
            "kv_aead_self_test",
            known_answer=True,
            wrong_key_rejected=True,
            ciphertext_tag_generation_nonce_rejected=True,
            round_trip=True,
        )


class IdlePrivateKV:
    def __init__(self, runner, device):
        self.device = device
        cfg = runner.kv_cache_config
        (group,) = cfg.kv_cache_groups
        (kernel_size,) = runner._kernel_block_sizes
        self.ratio, rem = divmod(group.kv_cache_spec.block_size, kernel_size)
        self.layers = [
            runner.compilation_config.static_forward_context[name].kv_cache
            for name in group.layer_names
        ]
        self.capacity = cfg.num_blocks
        if (
            rem
            or not self.ratio
            or not self.layers
            or any(
                t.ndim != 4
                or t.device != self.layers[0].device
                or t.dtype != torch.bfloat16
                or t.shape != self.layers[0].shape
                or t.shape[0] != cfg.num_blocks * self.ratio
                for t in self.layers
            )
        ):
            raise ValueError("Unsupported GPU KV page layout for private encryption")
        layer_bytes = self.layers[0][0].numel() * self.ratio * 2
        self.per_layer, rem = divmod(layer_bytes, RECORD_BYTES)
        if rem or not self.per_layer:
            raise ValueError(
                "Private KV requires whole 1 KiB records in each layer page"
            )
        self.records = self.per_layer * len(self.layers)
        self.tags = torch.empty(
            (cfg.num_blocks, self.records, 16), device=device, dtype=torch.uint8
        )
        self.gcm = GCM(device)
        self.gcm.self_test()
        self.keys = {}
        self.next_nonce = {}
        self.sealed = {}  # slot -> (tenant, generation, first nonce)

    def transition(self, opening, refs):
        ids = [b for b, _, _ in refs]
        owners = {owner for _, owner, _ in refs}
        if (
            not ids
            or len(set(ids)) != len(ids)
            or min(ids) <= 0
            or max(ids) >= self.capacity
            or len(owners) != 1
        ):
            raise ValueError("Invalid private KV transition")
        owner = owners.pop()
        if owner not in self.keys:
            if opening:
                raise ValueError("Unknown private KV key")
            self.keys[owner] = self.gcm.key(os.urandom(32))
            self.next_nonce[owner] = 0
            tenant_trace.emit("kv_aead_key_created", tenant=owner)
        base = self.next_nonce[owner]
        if not opening:
            limit = base + len(ids) * self.records
            if limit > RECORD_LIMIT:
                raise RuntimeError("Private KV key has reached its record limit")
            self.next_nonce[owner] = limit
        meta = []
        for i, (b, tenant, gen) in enumerate(refs):
            saved = self.sealed.get(b)
            if (
                gen < 1
                or (opening and (saved is None or saved[:2] != (tenant, gen)))
                or (not opening and saved is not None)
            ):
                raise ValueError("Private KV state, owner or generation mismatch")
            meta.append([b, gen, saved[2] if opening else base + i * self.records])
        metadata = torch.tensor(meta, device=self.device, dtype=torch.int64)
        indices = torch.tensor(
            [b * self.ratio + j for b in ids for j in range(self.ratio)],
            device=self.device,
            dtype=torch.int64,
        )
        shape = (len(self.layers), len(ids) * self.ratio, *self.layers[0].shape[1:])
        scratch = torch.empty(shape, device=self.device, dtype=torch.bfloat16)
        try:
            torch.cuda.synchronize(self.device)
            if tenant_trace.PRIVATE_OVERLAP and not opening:
                tenant_trace.emit(
                    "private_gpu_drained_before_seal",
                    tenant=owner,
                    refs=[[b, gen] for b, gen, _ in meta],
                )
            for view, work in zip(self.layers, scratch):
                torch.index_select(view, 0, indices, out=work)
            self.gcm.transform(
                opening,
                scratch,
                len(ids),
                self.per_layer,
                metadata,
                self.keys[owner],
                self.tags,
            )
            for view, work in zip(self.layers, scratch):
                view.index_copy_(0, indices, work)
        finally:
            scratch.zero_()
            torch.cuda.synchronize(self.device)
        for b, gen, nonce in meta:
            if opening:
                del self.sealed[b]
            else:
                self.sealed[b] = (owner, gen, nonce)
        if not tenant_trace.TIMING:
            tenant_trace.emit(
                "kv_aead_open" if opening else "kv_aead_seal",
                tenant=owner,
                refs=[[b, gen] for b, gen, _ in meta],
                bytes=len(ids) * self.records * RECORD_BYTES,
                layers=len(self.layers),
            )
