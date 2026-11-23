// SPDX-License-Identifier: Apache-2.0
// Experimental GPU implementation of AES-256-GCM for fixed 1 KiB records.
// One record never crosses a layer or KV page. All integers in GCM are big
// endian.
#include <stdint.h>

using byte = uint8_t;
using u64 = uint64_t;
constexpr unsigned RECORD = 1024;
__device__ __constant__ byte S[256] = {
    0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b,
    0xfe, 0xd7, 0xab, 0x76, 0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0,
    0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0, 0xb7, 0xfd, 0x93, 0x26,
    0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
    0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2,
    0xeb, 0x27, 0xb2, 0x75, 0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0,
    0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84, 0x53, 0xd1, 0x00, 0xed,
    0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
    0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f,
    0x50, 0x3c, 0x9f, 0xa8, 0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5,
    0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2, 0xcd, 0x0c, 0x13, 0xec,
    0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
    0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14,
    0xde, 0x5e, 0x0b, 0xdb, 0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c,
    0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79, 0xe7, 0xc8, 0x37, 0x6d,
    0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
    0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f,
    0x4b, 0xbd, 0x8b, 0x8a, 0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e,
    0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e, 0xe1, 0xf8, 0x98, 0x11,
    0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
    0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f,
    0xb0, 0x54, 0xbb, 0x16};

__device__ byte xtime(byte x) { return (x << 1) ^ ((x >> 7) * 0x1b); }

__device__ void aes(byte s[16], const byte* rk) {
  for (int i = 0; i < 16; i++) s[i] ^= rk[i];
  for (int round = 1; round <= 14; round++) {
    byte t[16];
    for (int c = 0; c < 4; c++)
      for (int r = 0; r < 4; r++) t[4 * c + r] = S[s[4 * ((c + r) % 4) + r]];
    for (int c = 0; c < 4; c++) {
      byte* v = t + 4 * c;
      byte parity = v[0] ^ v[1] ^ v[2] ^ v[3];
      for (int r = 0; r < 4; r++) {
        byte mixed =
            round == 14 ? v[r] : v[r] ^ parity ^ xtime(v[r] ^ v[(r + 1) % 4]);
        s[4 * c + r] = mixed ^ rk[16 * round + 4 * c + r];
      }
    }
  }
}

extern "C" __global__ void expand_key(byte* k) {
  byte rc = 1;
  for (int i = 32; i < 240; i += 4) {
    byte t[4];
    for (int j = 0; j < 4; j++) t[j] = k[i - 4 + j];
    if (i % 32 == 0) {
      byte a = t[0];
      t[0] = S[t[1]] ^ rc;
      t[1] = S[t[2]];
      t[2] = S[t[3]];
      t[3] = S[a];
      rc = xtime(rc);
    } else if (i % 32 == 16) {
      for (int j = 0; j < 4; j++) t[j] = S[t[j]];
    }
    for (int j = 0; j < 4; j++) k[i + j] = k[i - 32 + j] ^ t[j];
  }
  byte h[16] = {};
  aes(h, k);
  for (int i = 0; i < 16; i++) k[240 + i] = h[i];
}

__device__ void store64(byte* p, u64 v) {
  for (int i = 7; i >= 0; i--) {
    p[i] = v;
    v >>= 8;
  }
}
__device__ u64 load64(const byte* p) {
  u64 v = 0;
  for (int i = 0; i < 8; i++) v = (v << 8) | p[i];
  return v;
}

__device__ void counter(byte out[16], u64 nonce, unsigned ctr, const byte* rk) {
  out[0] = 'K';
  out[1] = 'V';
  out[2] = '0';
  out[3] = '1';
  store64(out + 4, nonce);
  for (int i = 15; i >= 12; i--) {
    out[i] = ctr;
    ctr >>= 8;
  }
  aes(out, rk);
}

struct U128 {
  u64 hi, lo;
};
__device__ U128 multiply(U128 x, U128 y) {
  U128 z = {0, 0};
  for (int i = 0; i < 128; i++) {
    u64 mask = 0 - (x.hi >> 63);
    z.hi ^= y.hi & mask;
    z.lo ^= y.lo & mask;
    x.hi = (x.hi << 1) | (x.lo >> 63);
    x.lo <<= 1;
    u64 reduction = (0 - (y.lo & 1)) & 0xe100000000000000ULL;
    y.lo = (y.lo >> 1) | (y.hi << 63);
    y.hi = (y.hi >> 1) ^ reduction;
  }
  return z;
}

// Scratch layout [layer, page in batch, record]. Descriptor [physical ID,
// generation, first nonce].
__device__ const u64* descriptor(u64 record, unsigned pages, unsigned per_layer,
                                 const u64* meta, u64& offset) {
  u64 page = record / per_layer;
  offset = (page / pages) * per_layer + record % per_layer;
  return meta + 3 * (page % pages);
}

extern "C" __global__ void crypt_ctr(byte* data, const byte* key,
                                     const u64* meta, unsigned pages,
                                     unsigned per_layer, u64 records) {
  u64 word = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  u64 rec = word / (RECORD / 16);
  if (rec >= records) return;
  u64 offset;
  auto m = descriptor(rec, pages, per_layer, meta, offset);
  byte pad[16];
  counter(pad, m[2] + offset, 2 + unsigned(word % (RECORD / 16)), key);
  for (int i = 0; i < 16; i++) data[16 * word + i] ^= pad[i];
}

extern "C" __global__ void auth_gcm(const byte* data, const byte* key,
                                    const u64* meta, unsigned pages,
                                    unsigned per_layer, u64 records, byte* tags,
                                    unsigned* bad, unsigned verify) {
  u64 rec = (u64)blockIdx.x * blockDim.x + threadIdx.x;
  if (rec >= records) return;
  u64 offset;
  auto m = descriptor(rec, pages, per_layer, meta, offset);
  U128 h = {load64(key + 240), load64(key + 248)};
  U128 y = multiply({m[0], m[1]}, h);  // One full block of AAD.
  for (unsigned i = 0; i < RECORD; i += 16) {
    const byte* p = data + rec * RECORD + i;
    y = multiply({y.hi ^ load64(p), y.lo ^ load64(p + 8)}, h);
  }
  y = multiply({y.hi ^ 128, y.lo ^ (RECORD * 8)}, h);
  byte mask[16];
  counter(mask, m[2] + offset, 1, key);
  y.hi ^= load64(mask);
  y.lo ^= load64(mask + 8);
  byte* tag = tags + 16 * (m[0] * (records / pages) + offset);
  if (verify) {
    if (((y.hi ^ load64(tag)) | (y.lo ^ load64(tag + 8))) != 0)
      atomicOr(bad, 1u);
  } else {
    store64(tag, y.hi);
    store64(tag + 8, y.lo);
  }
}
