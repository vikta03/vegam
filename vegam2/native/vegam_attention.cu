// Two TensorRT layers for VEGAM 2: VegamAttention, the whole attention step of a
// block, and VegamSight, the table of which pieces see which squares.
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The ordinary graph builds a 12 x 64 x 64 table per position in many small
// steps (narrow projection, gate, low-rank pattern, vision table, fixed table)
// and sends each of them through graphics memory. Here the tables stay inside
// the chip. The mathematics and the trained numbers are unchanged:
//   S[h][i][j] = q.k/sqrt(32) + sum_r L[h][i][r] g[h][r] R[h][j][r] + fixed[h][i][j] + vision[h][relations(i,j)]
//   y = softmax(S) v,   g = tanh(W2 gelu(W1 (c + cb) + b1) + b2)
// Inputs: 0 x     half  [B,64,1168]: q (12x32), k, v, 8 narrow numbers c, 8 unused (keeps rows 32-byte aligned)
//         1 rel   half  [B,64,64]: 1024 + the 8 yes/no relations of a pair of squares as a number 0..255
//                                 (between 1024 and 2048 the last 8 bits of a 16-bit float are that number itself)
//         2 wf    float [WF]: cb[8] b1[128] b2[192] vision[12][256]
//         3 wh    half  [WH]: L[12][64][16] R[12][64][16] fixed[12][64][64] W1[512][128] W2[128][192]
// Output: 0 y     half  [B,64,384]
#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <cstdint>
#include <cstring>
#include <new>

namespace vegam {
constexpr int H = 12, D = 32, RANK = 16, COLS = 1168, NARROW = 1152;
constexpr int VIS = 8 + 128 + 192, WF = VIS + H * 256;
constexpr int RR = H * 64 * RANK, FIX = 2 * RR, GW = FIX + H * 4096, WH = GW + 512 * 128 + 128 * 192;

// First layer of the gate: 4 blocks per position, 32 of its 128 hidden numbers each.
constexpr int HID = 128, SLICES = 4;
__global__ void Gate(const __half* x, const float* wf, const __half* w1, float* hid) {
  __shared__ float part[512];
  const int p = blockIdx.x / SLICES, slice = blockIdx.x % SLICES, t = threadIdx.x, lane = t & 31, from = (t >> 5) * 32;
  x += size_t(p) * 64 * COLS + NARROW; w1 += slice * 32 + lane; float s = 0;
  #pragma unroll
  for (int i = 0; i < 32; i++) {
    const int n = from + i;
    s += (__half2float(x[(n >> 3) * COLS + (n & 7)]) + wf[n & 7]) * __half2float(w1[n * HID]);
  }
  part[t] = s;
  __syncthreads();
  if (t < 128) {
    s = part[t] + part[t + 128] + part[t + 256] + part[t + 384];
    part[t] = s;
  }
  __syncthreads();
  if (t < 32) {
    s = part[t] + part[t + 32] + part[t + 64] + part[t + 96] + wf[8 + slice * 32 + t];
    hid[size_t(p) * HID + slice * 32 + t] = .5f * s * (1.f + erff(s * .70710678118654752f));
  }
}

// One block of 256 threads per position and head. Everything from graphics
// memory is asked for at the start, so the block waits for it only once.
__global__ void Attend(const __half* x, const __half* rel, const float* wf, const __half* wh, const float* hid, __half* y) {
  using namespace nvcuda;
  __shared__ __align__(32) __half lg[64 * RANK];
  __shared__ __align__(32) float S[4096];
  __shared__ float vis[256], gate[RANK];
  const int b = blockIdx.x / H, h = blockIdx.x % H, t = threadIdx.x, w = t >> 5, lane = t & 31;
  x += size_t(b) * 64 * COLS + h * D; rel += size_t(b) * 4096; hid += b * HID; y += size_t(b) * 64 * H * D + h * D;
  const __half *L = wh + h * 64 * RANK, *R = wh + RR + h * 64 * RANK, *fixed = wh + FIX + h * 4096, *w2 = wh + GW + 512 * HID + h * RANK;
  typedef wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> Rows;
  typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> Cols;
  typedef wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> Vals;
  const int r0 = (w >> 2) * 16, c0 = (w & 3) * 16;  // this warp's two tiles: rows r0 and r0+32, columns c0
  Rows Q[4]; Cols K[2], RC; Vals V[4];
  #pragma unroll
  for (int k = 0; k < 2; k++) {
    wmma::load_matrix_sync(Q[k], x + r0 * COLS + k * 16, COLS);
    wmma::load_matrix_sync(Q[k + 2], x + (r0 + 32) * COLS + k * 16, COLS);
    wmma::load_matrix_sync(K[k], x + c0 * COLS + H * D + k * 16, COLS);
  }
  wmma::load_matrix_sync(RC, R + c0 * RANK, RANK);
  const int vc = (w & 1) * 16, vr = (w >> 1) * 16;
  #pragma unroll
  for (int k = 0; k < 4; k++) wmma::load_matrix_sync(V[k], x + k * 16 * COLS + 2 * H * D + vc, COLS);
  // Each lane handles two neighbouring columns of 8 rows.
  __half2 f[8]; unsigned e[8]; const int first = w * 8 * 32 + lane;
  #pragma unroll
  for (int r = 0; r < 8; r++) {
    f[r] = reinterpret_cast<const __half2*>(fixed)[first + r * 32];
    e[r] = reinterpret_cast<const unsigned*>(rel)[first + r * 32];
  }
  const __half2 l0 = reinterpret_cast<const __half2*>(L)[t], l1 = reinterpret_cast<const __half2*>(L)[t + 256];
  vis[t] = wf[VIS + h * 256 + t];
  // Second layer of the gate: this head's 16 values, 16 threads each.
  float s = 0; const int j = t & 15, from = t >> 4;
  #pragma unroll
  for (int i = 0; i < 8; i++) s += hid[from * 8 + i] * __half2float(w2[(from * 8 + i) * H * RANK + j]);
  #pragma unroll
  for (int d = 16; d < 32; d <<= 1) s += __shfl_xor_sync(0xffffffff, s, d);
  S[t] = s;
  __syncthreads();
  if (t < 16) gate[t] = tanhf(S[t] + S[t + 32] + S[t + 64] + S[t + 96] + S[t + 128] + S[t + 160] + S[t + 192] + S[t + 224] + wf[8 + HID + h * RANK + t]);
  __syncthreads();
  const __half2 gj = __floats2half2_rn(gate[2 * (t & 7)], gate[2 * (t & 7) + 1]);
  reinterpret_cast<__half2*>(lg)[t] = __hmul2(l0, gj); reinterpret_cast<__half2*>(lg)[t + 256] = __hmul2(l1, gj);
  __syncthreads();
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2];
  #pragma unroll
  for (int n = 0; n < 2; n++) {
    Rows A;
    wmma::fill_fragment(acc[n], 0.f);
    wmma::mma_sync(acc[n], Q[2 * n], K[0], acc[n]);
    wmma::mma_sync(acc[n], Q[2 * n + 1], K[1], acc[n]);
    for (int i = 0; i < acc[n].num_elements; i++) acc[n].x[i] *= .17677669529663687f;
    wmma::load_matrix_sync(A, lg + (r0 + 32 * n) * RANK, RANK);
    wmma::mma_sync(acc[n], A, RC, acc[n]);
  }
  __syncthreads();
  wmma::store_matrix_sync(S + r0 * 64 + c0, acc[0], 64, wmma::mem_row_major);
  wmma::store_matrix_sync(S + (r0 + 32) * 64 + c0, acc[1], 64, wmma::mem_row_major);
  __syncthreads();
  // Each warp turns 8 rows into probabilities, all 8 at once. The results (16
  // bit) take the first half of the row's own space: every lane has read its
  // numbers before the sums below, and no other warp touches these rows.
  {
    float u[8], v[8], m[8], q[8];
    #pragma unroll
    for (int r = 0; r < 8; r++) {
      const float2 z = reinterpret_cast<const float2*>(S)[first + r * 32], o = __half22float2(f[r]);
      u[r] = z.x + o.x + vis[e[r] & 255];
      v[r] = z.y + o.y + vis[e[r] >> 16 & 255];
      m[r] = fmaxf(u[r], v[r]);
    }
    #pragma unroll
    for (int d = 16; d; d >>= 1)
      #pragma unroll
      for (int r = 0; r < 8; r++) m[r] = fmaxf(m[r], __shfl_xor_sync(0xffffffff, m[r], d));
    #pragma unroll
    for (int r = 0; r < 8; r++) { u[r] = expf(u[r] - m[r]); v[r] = expf(v[r] - m[r]); q[r] = u[r] + v[r]; }
    #pragma unroll
    for (int d = 16; d; d >>= 1)
      #pragma unroll
      for (int r = 0; r < 8; r++) q[r] += __shfl_xor_sync(0xffffffff, q[r], d);
    #pragma unroll
    for (int r = 0; r < 8; r++) {
      const float i = 1.f / q[r];
      reinterpret_cast<__half2*>(S + (w * 8 + r) * 64)[lane] = __floats2half2_rn(u[r] * i, v[r] * i);
    }
  }
  __syncthreads();
  {
    // The result (32 bit) takes the other half of each row.
    Rows A;
    wmma::fill_fragment(acc[0], 0.f);
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      wmma::load_matrix_sync(A, reinterpret_cast<const __half*>(S + vr * 64) + k * 16, 128);
      wmma::mma_sync(acc[0], A, V[k], acc[0]);
    }
    wmma::store_matrix_sync(S + vr * 64 + 32 + vc, acc[0], 64, wmma::mem_row_major);
  }
  __syncthreads();
  #pragma unroll
  for (int r = 0; r < 4; r++) {
    const int i = w * 8 + r * 2 + (lane >> 4), d = lane & 15; const float2 z = reinterpret_cast<const float2*>(S + i * 64 + 32)[d];
    reinterpret_cast<__half2*>(y + i * H * D)[d] = __floats2half2_rn(z.x, z.y);
  }
}

// One block of 512 threads per position: which pieces see which squares.
// Input: the position as 64 x 120 numbers, of which the first 12 say which piece
// stands there (own pawn, knight, bishop, rook, queen, king, then the opponent's).
// Output: for each pair (i, j) 1024 + 8 bits: own piece on i sees j, sees j through
// exactly one piece, the same for the opponent, then the same four from j to i.
__global__ void Sight(const __half* f, __half* out) {
  __shared__ unsigned char piece[64], sees[4096];
  __shared__ unsigned occ[2];
  const int t = threadIdx.x;
  f += size_t(blockIdx.x) * 64 * 120; out += size_t(blockIdx.x) * 4096;
  if (t < 2) occ[t] = 0;
  __syncthreads();
  if (t < 64) {
    int p = 12;
    #pragma unroll
    for (int k = 0; k < 12; k++) if (__half2float(f[t * 120 + k]) > .5f) p = k;
    piece[t] = p;
    if (p < 12) atomicOr(&occ[t >> 5], 1u << (t & 31));
  }
  __syncthreads();
  const unsigned long long all = (unsigned long long)occ[1] << 32 | occ[0];
  #pragma unroll 1
  for (int n = t; n < 4096; n += 512) {
    const int i = n >> 6, j = n & 63, p = piece[i], dr = (j >> 3) - (i >> 3), df = (j & 7) - (i & 7), ar = abs(dr), af = abs(df), kind = p % 6;
    int r = 0;
    if (p < 12 && i != j) {
      bool near = false;
      if (kind == 0) near = af == 1 && dr == (p < 6 ? 1 : -1);
      if (kind == 1) near = ar * af == 2;
      if (kind == 5) near = max(ar, af) == 1;
      if (near) r = 1;
      if ((ar == af && (kind == 2 || kind == 4)) || ((!dr || !df) && (kind == 3 || kind == 4))) {
        const int step = ((dr > 0) - (dr < 0)) * 8 + (df > 0) - (df < 0), far = max(ar, af); int between = 0;
        for (int k = 1, q = i + step; k < far; k++, q += step) between += int(all >> q & 1);
        r = between == 0 ? 1 : between == 1 ? 2 : 0;
      }
      if (p >= 6) r <<= 2;
    }
    sees[n] = r;
  }
  __syncthreads();
  for (int n = t; n < 4096; n += 512)
    reinterpret_cast<unsigned short*>(out)[n] = 0x6400 | sees[n] | sees[(n & 63) << 6 | n >> 6] << 4;  // 0x6400 is 1024
}

using namespace nvinfer1;
// What both layers share; T is the layer itself.
template <class T> class Layer : public IPluginV3, public IPluginV3OneCore, public IPluginV3OneBuild, public IPluginV3OneRuntime {
 public:
  IPluginCapability* getCapabilityInterface(PluginCapabilityType type) noexcept override {
    if (type == PluginCapabilityType::kCORE) return static_cast<IPluginV3OneCore*>(this);
    if (type == PluginCapabilityType::kBUILD) return static_cast<IPluginV3OneBuild*>(this);
    if (type == PluginCapabilityType::kRUNTIME) return static_cast<IPluginV3OneRuntime*>(this);
    return nullptr;
  }
  IPluginV3* clone() noexcept override { return new (std::nothrow) T(); }
  IPluginV3* attachToContext(IPluginResourceContext*) noexcept override { return clone(); }
  const char* getPluginName() const noexcept override { return T::NAME; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  const char* getPluginNamespace() const noexcept override { return "nextchess"; }
  int32_t getNbOutputs() const noexcept override { return 1; }
  int32_t getOutputDataTypes(DataType* out, int32_t no, const DataType*, int32_t ni) const noexcept override {
    if (ni != T::INPUTS || no != 1) return 1;
    out[0] = DataType::kHALF; return 0;
  }
  int32_t getOutputShapes(const DimsExprs* in, int32_t ni, const DimsExprs*, int32_t, DimsExprs* out, int32_t no,
                          IExprBuilder& e) noexcept override {
    if (ni != T::INPUTS || no != 1) return 1;
    out[0].nbDims = 3; out[0].d[0] = in[0].d[0]; out[0].d[1] = e.constant(64); out[0].d[2] = e.constant(T::WIDTH); return 0;
  }
  const PluginFieldCollection* getFieldsToSerialize() noexcept override { return &none_; }
 private:
  PluginFieldCollection none_{0, nullptr};
};
class Attention final : public Layer<Attention> {
 public:
  static constexpr const char* NAME = "VegamAttention";
  static constexpr int INPUTS = 4, WIDTH = H * D;
  bool supportsFormatCombination(int32_t pos, const DynamicPluginTensorDesc* io, int32_t ni, int32_t no) noexcept override {
    return ni == 4 && no == 1 && io[pos].desc.format == TensorFormat::kLINEAR &&
           io[pos].desc.type == (pos == 2 ? DataType::kFLOAT : DataType::kHALF);
  }
  int32_t configurePlugin(const DynamicPluginTensorDesc* in, int32_t ni, const DynamicPluginTensorDesc*, int32_t no) noexcept override {
    if (ni != 4 || no != 1) return 1;
    const Dims &x = in[0].desc.dims, &r = in[1].desc.dims, &f = in[2].desc.dims, &h = in[3].desc.dims;
    return !(x.nbDims == 3 && x.d[1] == 64 && x.d[2] == COLS && r.nbDims == 3 && r.d[1] == 64 && r.d[2] == 64 &&
             f.nbDims == 1 && f.d[0] == WF && h.nbDims == 1 && h.d[0] == WH);
  }
  size_t getWorkspaceSize(const DynamicPluginTensorDesc* in, int32_t, const DynamicPluginTensorDesc*, int32_t) const noexcept override {
    return size_t(in[0].max.d[0]) * HID * sizeof(float);
  }
  int32_t onShapeChange(const PluginTensorDesc* in, int32_t, const PluginTensorDesc*, int32_t) noexcept override {
    return in[0].dims.d[0] != in[1].dims.d[0];
  }
  int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc*, const void* const* i, void* const* o, void* work,
                  cudaStream_t s) noexcept override {
    const int B = in[0].dims.d[0];
    // The matrix instructions need 32-byte aligned addresses.
    if (B <= 0 || (uintptr_t(i[0]) | uintptr_t(i[3])) % 32) return 1;
    const auto x = static_cast<const __half*>(i[0]), rel = static_cast<const __half*>(i[1]), wh = static_cast<const __half*>(i[3]);
    const auto wf = static_cast<const float*>(i[2]); const auto g = static_cast<float*>(work);
    Gate<<<B * SLICES, 512, 0, s>>>(x, wf, wh + GW, g);
    Attend<<<B * H, 256, 0, s>>>(x, rel, wf, wh, g, static_cast<__half*>(o[0]));
    return int(cudaGetLastError());
  }
};

class SightLayer final : public Layer<SightLayer> {
 public:
  static constexpr const char* NAME = "VegamSight";
  static constexpr int INPUTS = 1, WIDTH = 64;
  bool supportsFormatCombination(int32_t pos, const DynamicPluginTensorDesc* io, int32_t ni, int32_t no) noexcept override {
    return ni == 1 && no == 1 && io[pos].desc.format == TensorFormat::kLINEAR && io[pos].desc.type == DataType::kHALF;
  }
  int32_t configurePlugin(const DynamicPluginTensorDesc* in, int32_t ni, const DynamicPluginTensorDesc*, int32_t no) noexcept override {
    if (ni != 1 || no != 1) return 1;
    const Dims& f = in[0].desc.dims;
    return !(f.nbDims == 3 && f.d[1] == 64 && f.d[2] == 120);
  }
  int32_t onShapeChange(const PluginTensorDesc*, int32_t, const PluginTensorDesc*, int32_t) noexcept override { return 0; }
  int32_t enqueue(const PluginTensorDesc* in, const PluginTensorDesc*, const void* const* i, void* const* o, void*,
                  cudaStream_t s) noexcept override {
    if (in[0].dims.d[0] <= 0) return 1;
    Sight<<<unsigned(in[0].dims.d[0]), 512, 0, s>>>(static_cast<const __half*>(i[0]), static_cast<__half*>(o[0]));
    return int(cudaGetLastError());
  }
};

template <class T> class Creator final : public IPluginCreatorV3One {
 public:
  const char* getPluginName() const noexcept override { return T::NAME; }
  const char* getPluginVersion() const noexcept override { return "1"; }
  const char* getPluginNamespace() const noexcept override { return "nextchess"; }
  const PluginFieldCollection* getFieldNames() noexcept override { return &none_; }
  IPluginV3* createPlugin(const char*, const PluginFieldCollection*, TensorRTPhase) noexcept override { return new (std::nothrow) T(); }
 private:
  PluginFieldCollection none_{0, nullptr};
};
// Registered by hand: the convenience macro knows only the empty namespace.
static Creator<Attention> attention;
static Creator<SightLayer> sight;
static const bool registered = getPluginRegistry()->registerCreator(attention, "nextchess") && getPluginRegistry()->registerCreator(sight, "nextchess");
}  // namespace vegam
