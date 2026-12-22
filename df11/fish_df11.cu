// 12.1-bit lossless expert weights for the Thinker's routed experts at small batches (about two rows per expert).
// Format and decode from eka_vllm_fast/csrc/df11.cu. New here: one routing kernel, 8-row blocks, overlapped launches (PDL), FP32 combine.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <stdint.h>
#define DI __device__ __forceinline__

DI uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DI void mma16816(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DI void ldsm_x4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
DI void ldsm_x2(uint32_t* r0, uint32_t* r1, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(*r0), "=r"(*r1) : "r"((uint32_t)__cvta_generic_to_shared(p)));
}
DI uint4 ldg16(const void* p) { uint4 r; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p)); return r; }
DI uint2 ldg8(const void* p) { uint2 r; asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];" : "=r"(r.x), "=r"(r.y) : "l"(p)); return r; }
DI uint32_t ldg1(const uint8_t* p) { uint32_t r; asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];" : "=r"(r) : "l"(p)); return r; }
DI uint32_t dec_pair(uint32_t smw, int hi, uint32_t ob, uint32_t B2) {
  uint32_t P = prmt(smw, 0u, hi ? 0x4342u : 0x4140u);
  uint32_t M = (P & 0x007F007Fu) | ((P << 8) & 0x80008000u), O = (ob & 0x0Fu) | ((ob & 0xF0u) << 12);
  return M | ((O + B2) << 7);
}
DI float b2f(__nv_bfloat16 x) { return __bfloat162float(x); }
DI __nv_bfloat16 f2b(float x) { return __float2bfloat16_rn(x); }

struct Tile { uint4 s0, s1; uint2 o0, o1; uint32_t b0, b1; };
struct Esc { const int* ptr; const int16_t* k; const __nv_bfloat16* val; const __nv_bfloat16* clamp; };

// [n] expert ids -> blocks of up to bm rows of one expert, experts and rows in rising order. sid[blk*bm+i] = row (n: empty), eid[blk] = expert (-1: no block).
// Ids outside 0..255 (vLLM marks padding with -1) get no block; combine leaves them out.
__global__ void route_k(const int* __restrict__ ids, int n, int bm, int nblk, int* __restrict__ sid, int* __restrict__ eid) {
  __shared__ int id[512], cnt[256], off[256];
  const int t = threadIdx.x;
  cnt[t] = 0;
  for (int i = t; i < n; i += 256) id[i] = ids[i];
  for (int i = t; i < nblk * bm; i += 256) sid[i] = n;
  for (int i = t; i < nblk; i += 256) eid[i] = -1;
  __syncthreads();
  for (int i = t; i < n; i += 256) if ((unsigned)id[i] < 256u) atomicAdd(&cnt[id[i]], 1);
  __syncthreads();
  int o = 0;
  for (int e = 0; e < t; ++e) o += (cnt[e] + bm - 1) / bm;
  off[t] = o;
  for (int j = 0; j * bm < cnt[t]; ++j) eid[o + j] = t;
  __syncthreads();
  for (int i = t; i < n; i += 256) {
    if ((unsigned)id[i] >= 256u) continue;
    int r = 0;
    for (int j = 0; j < i; ++j) r += id[j] == id[i];
    sid[off[id[i]] * bm + r] = i;
  }
}

// ACT: weight rows are [gate_0, up_0, gate_1, ...] and C = bf16(silu(g) * u), FP32 in between as FlashInfer does. !ACT: the ids were ready before the previous kernel
// began, so the first tiles are fetched while that one finishes.
template <int BM, int WARPS, bool ACT, bool PDL>
__global__ void __launch_bounds__(WARPS * 32)
mm_k(const __nv_bfloat16* __restrict__ X, int xdiv, const int* __restrict__ sid, const int* __restrict__ eid, int nv, const uint8_t* __restrict__ SM,
     const uint8_t* __restrict__ OFF, const uint8_t* __restrict__ BASE, __nv_bfloat16* __restrict__ C, int N, int K, Esc esc) {
  extern __shared__ __align__(16) unsigned char smem_raw[];
  int* ids = (int*)smem_raw;
  __nv_bfloat16* As = (__nv_bfloat16*)(smem_raw + 64);
  if (PDL && ACT) cudaGridDependencySynchronize();
  if (PDL) cudaTriggerProgrammaticLaunchCompletion();
  const int KS = K + 8, blk = blockIdx.y, e = eid[blk];
  if (e < 0) return;
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, G = N / 8, T = K / 64, g0 = (blockIdx.x * WARPS + warp) * 2;
  const int r = lane >> 2, q = lane & 3;
  const size_t i0 = ((size_t)e * G + g0) * T, i1 = i0 + T;
  auto load = [&](int t) {
    Tile x;
    x.s0 = ldg16(SM + (i0 + t) * 512 + lane * 16); x.o0 = ldg8(OFF + (i0 + t) * 256 + lane * 8); x.b0 = ldg1(BASE + (i0 + t) * 8 + r);
    x.s1 = ldg16(SM + (i1 + t) * 512 + lane * 16); x.o1 = ldg8(OFF + (i1 + t) * 256 + lane * 8); x.b1 = ldg1(BASE + (i1 + t) * 8 + r);
    return x;
  };
  Tile cur = load(0);
  if (PDL && !ACT) cudaGridDependencySynchronize();
  if (threadIdx.x < BM) ids[threadIdx.x] = sid[blk * BM + threadIdx.x];
  __syncthreads();
  const int kv = K / 8;
  for (int i = threadIdx.x; i < BM * kv; i += blockDim.x) {
    const int rr = i / kv, c = (i % kv) * 8, id = ids[rr];
    uint4 v = make_uint4(0, 0, 0, 0);
    if (id < nv) v = *(const uint4*)&X[(size_t)(id / xdiv) * K + c];
    *(uint4*)&As[rr * KS + c] = v;
  }
  __syncthreads();
  float acc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
  for (int t = 0; t < T; ++t) {
    Tile nxt = cur;
    if (t + 1 < T) nxt = load(t + 1);
    uint32_t af[4][4];
#pragma unroll
    for (int s = 0; s < 4; ++s) {
      if (BM == 16) ldsm_x4(af[s], &As[(lane & 15) * KS + t * 64 + s * 16 + (lane >> 4) * 8]);
      else { ldsm_x2(&af[s][0], &af[s][2], &As[(lane & 7) * KS + t * 64 + s * 16 + ((lane >> 3) & 1) * 8]); af[s][1] = af[s][3] = 0u; }
    }
#pragma unroll
    for (int gi = 0; gi < 2; ++gi) {
      const uint4 sv = gi ? cur.s1 : cur.s0;
      const uint2 ov = gi ? cur.o1 : cur.o0;
      const uint32_t bb = gi ? cur.b1 : cur.b0, B2 = bb | (bb << 16);
      const uint32_t sw[4] = {sv.x, sv.y, sv.z, sv.w}, ow[2] = {ov.x, ov.y};
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t o2 = ow[s >> 1] >> (16 * (s & 1));
        mma16816(acc[gi], af[s], dec_pair(sw[s], 0, o2 & 0xFFu, B2), dec_pair(sw[s], 1, (o2 >> 8) & 0xFFu, B2));
      }
    }
    cur = nxt;
  }
#pragma unroll
  for (int gi = 0; gi < 2; ++gi) {
    const int n = (g0 + gi) * 8 + 2 * q;
#pragma unroll
    for (int h = 0; h < BM / 8; ++h) {
      const int id = ids[r + 8 * h];
      if (id >= nv) continue;
      float v[2] = {acc[gi][2 * h], acc[gi][2 * h + 1]};
      if (esc.ptr != nullptr) {                            // escapes: a * (true - clamped) in FP32, before any rounding
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          const size_t row = (size_t)e * N + n + c;
          for (int i = __ldg(esc.ptr + row), end = __ldg(esc.ptr + row + 1); i < end; ++i) {
            const float a = b2f(As[(r + 8 * h) * KS + esc.k[i]]);
            v[c] = fmaf(-a, b2f(esc.clamp[i]), fmaf(a, b2f(esc.val[i]), v[c]));
          }
        }
      }
      if (ACT) {
        C[(size_t)id * (N / 2) + n / 2] = f2b(v[0] / (1.0f + expf(-v[0])) * v[1]);
      } else *(__nv_bfloat162*)&C[(size_t)id * N + n] = __floats2bfloat162_rn(v[0], v[1]);
    }
  }
}

// out[t] = bf16(sum_k scale[t,k] * y[t,k]) in FP32 and fixed order, as FlashInfer's moeUnpermuteKernel
template <bool PDL>
__global__ void combine_k(const __nv_bfloat16* __restrict__ Y, const int* __restrict__ ids, int experts, const float* __restrict__ w, __nv_bfloat16* __restrict__ out, int H, int topk) {
  if (PDL) cudaGridDependencySynchronize();
  const int t = blockIdx.x;
  for (int i = threadIdx.x + blockIdx.y * blockDim.x; i < H / 4; i += blockDim.x * gridDim.y) {
    float a[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = 0; k < topk; ++k) {
      if ((unsigned)ids[t * topk + k] >= (unsigned)experts) continue;
      const float f = w[t * topk + k];
      __align__(8) __nv_bfloat16 p[4];
      *(uint2*)p = *(const uint2*)&Y[((size_t)t * topk + k) * H + i * 4];
#pragma unroll
      for (int j = 0; j < 4; ++j) a[j] += b2f(p[j]) * f;
    }
    __align__(8) __nv_bfloat16 o[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) o[j] = f2b(a[j]);
    *(uint2*)&out[(size_t)t * H + i * 4] = *(uint2*)o;
  }
}

// where packed row n of an interleaved matrix goes: 0 as it is, 1 [gate; up], 2 FlashInfer's [up 32 | gate 32 | ...]
DI int row_of(int n, int N, int inter) {
  const int j = n >> 1, up = n & 1;
  return inter == 0 ? n : inter == 1 ? up * (N / 2) + j : (j / 32) * 64 + (up ? 0 : 32) + j % 32;
}

// one layer back to [E, N, K] BF16
__global__ void unpack_k(const uint8_t* __restrict__ SM, const uint8_t* __restrict__ OFF, const uint8_t* __restrict__ BASE, __nv_bfloat16* __restrict__ W, int E, int N, int K, int inter) {
  const int G = N / 8, T = K / 64;
  const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, idx = tid >> 5, eg = idx / T;
  if (tid >= (size_t)E * G * T * 32) return;
  const int lane = (int)(tid & 31), t = (int)(idx % T), g = (int)(eg % G), e = (int)(eg / G), r = lane >> 2, q = lane & 3;
  const uint4 sv = ldg16(SM + idx * 512 + lane * 16);
  const uint2 ov = ldg8(OFF + idx * 256 + lane * 8);
  const uint32_t bb = ldg1(BASE + idx * 8 + r), B2 = bb | (bb << 16), sw[4] = {sv.x, sv.y, sv.z, sv.w}, ow[2] = {ov.x, ov.y};
  const int nr = row_of(g * 8 + r, N, inter);
  __nv_bfloat16* row = W + ((size_t)e * N + nr) * K + t * 64;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    *(uint32_t*)(row + 16 * (j >> 1) + 2 * q + ((j & 1) ? 8 : 0)) = dec_pair(sw[j >> 1], j & 1, (ow[j >> 2] >> (8 * (j & 3))) & 0xFFu, B2);
}
__global__ void fix_k(__nv_bfloat16* __restrict__ W, Esc x, int E, int N, int K, int inter) {
  const size_t row = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= (size_t)E * N) return;
  const int e = (int)(row / N), n = (int)(row % N), nr = row_of(n, N, inter);
  for (int i = x.ptr[row]; i < x.ptr[row + 1]; ++i) W[((size_t)e * N + nr) * K + x.k[i]] = x.val[i];
}

using Ten = torch::Tensor;
static Esc esc_of(const std::vector<Ten>& w) {
  if (w[3].numel() == 0) return Esc{nullptr, nullptr, nullptr, nullptr};
  return Esc{w[3].data_ptr<int>(), (const int16_t*)w[4].data_ptr(), (const __nv_bfloat16*)w[5].data_ptr(), (const __nv_bfloat16*)w[6].data_ptr()};
}
template <typename... P, typename... A>
static void go(void (*k)(P...), dim3 grid, int threads, size_t smem, bool pdl, A... a) {
  cudaLaunchConfig_t c = {};
  c.gridDim = grid; c.blockDim = dim3(threads); c.dynamicSmemBytes = smem; c.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  c.attrs = at; c.numAttrs = pdl ? 1 : 0;
  cudaError_t r = cudaLaunchKernelEx(&c, k, a...);
  TORCH_CHECK(r == cudaSuccess, cudaGetErrorString(r));
}
void route(Ten ids, int64_t bm, Ten sid, Ten eid) {
  TORCH_CHECK(ids.numel() <= 512);
  go(route_k, dim3(1), 256, 0, false, (const int*)ids.data_ptr<int>(), (int)ids.numel(), (int)bm, (int)eid.numel(), sid.data_ptr<int>(), eid.data_ptr<int>());
}
template <int BM, int WARPS, bool ACT, bool PDL>
static void mm_t(Ten X, int64_t xdiv, Ten sid, Ten eid, int64_t nv, const std::vector<Ten>& W, Ten C, int64_t N, int64_t K) {
  size_t smem = 64 + (size_t)BM * (K + 8) * 2;
  auto k = mm_k<BM, WARPS, ACT, PDL>;
  cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  go(k, dim3((unsigned)(N / 16 / WARPS), (unsigned)eid.numel()), WARPS * 32, smem, PDL, (const __nv_bfloat16*)X.data_ptr(), (int)xdiv, (const int*)sid.data_ptr<int>(),
     (const int*)eid.data_ptr<int>(), (int)nv, (const uint8_t*)W[0].data_ptr<uint8_t>(), (const uint8_t*)W[1].data_ptr<uint8_t>(), (const uint8_t*)W[2].data_ptr<uint8_t>(),
     (__nv_bfloat16*)C.data_ptr(), (int)N, (int)K, esc_of(W));
}
void mm(Ten X, int64_t xdiv, Ten sid, Ten eid, int64_t nv, std::vector<Ten> W, Ten C, int64_t N, int64_t K, bool act, int64_t bm, int64_t warps, bool pdl) {
#define GO(B_, W_, A_, P_) if (bm == B_ && warps == W_ && act == A_ && pdl == P_) return mm_t<B_, W_, A_, P_>(X, xdiv, sid, eid, nv, W, C, N, K);
#define GA(B_, W_) GO(B_, W_, true, true) GO(B_, W_, false, true) GO(B_, W_, true, false) GO(B_, W_, false, false)
  GA(8, 4) GA(8, 8) GA(16, 8)
  TORCH_CHECK(false, "no such variant");
}
void combine(Ten Y, Ten ids, int64_t experts, Ten w, Ten out, int64_t topk, bool pdl) {
  go(pdl ? combine_k<true> : combine_k<false>, dim3((unsigned)out.size(0), 2), 256, 0, pdl, (const __nv_bfloat16*)Y.data_ptr(), (const int*)ids.data_ptr<int>(), (int)experts, (const float*)w.data_ptr<float>(),
     (__nv_bfloat16*)out.data_ptr(), (int)out.size(1), (int)topk);
}
void unpack(std::vector<Ten> P, Ten W, int64_t inter) {
  int E = W.size(0), N = W.size(1), K = W.size(2);
  size_t total = (size_t)E * (N / 8) * (K / 64) * 32;
  go(unpack_k, dim3((unsigned)((total + 255) / 256)), 256, 0, false, (const uint8_t*)P[0].data_ptr<uint8_t>(), (const uint8_t*)P[1].data_ptr<uint8_t>(),
     (const uint8_t*)P[2].data_ptr<uint8_t>(), (__nv_bfloat16*)W.data_ptr(), E, N, K, (int)inter);
  if (P[3].numel()) go(fix_k, dim3((unsigned)(((size_t)E * N + 255) / 256)), 256, 0, false, (__nv_bfloat16*)W.data_ptr(), esc_of(P), E, N, K, (int)inter);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("route", &route); m.def("mm", &mm); m.def("combine", &combine); m.def("unpack", &unpack);
}
