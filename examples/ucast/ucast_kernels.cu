// Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Optional U-Cast training updates and inference-only padding.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <vector>

#include "paddle/extension.h"

// Multi-tensor EMA and Muon updates preserve the original FP32 roundings.
constexpr int kBatch = 64;
constexpr int kChunk = 65536;
struct EmaBatch {
  float* shadow[kBatch];
  const float* param[kBatch];
  int64_t size[kBatch];
  int start[kBatch];
  int count;
};
__device__ __forceinline__ float Update(float shadow,
                                        float param,
                                        float alpha) {
  return __fsub_rn(shadow, __fmul_rn(alpha, __fsub_rn(shadow, param)));
}
__global__ void EmaKernel(EmaBatch batch, float alpha) {
  int lo = 0, hi = batch.count;
  while (lo + 1 < hi) {
    int mid = (lo + hi) / 2;
    if (batch.start[mid] <= blockIdx.x)
      lo = mid;
    else
      hi = mid;
  }
  int tensor = lo;
  int64_t offset = int64_t(blockIdx.x - batch.start[tensor]) * kChunk;
  int64_t limit = min(int64_t(kChunk), batch.size[tensor] - offset);
  float* shadow = batch.shadow[tensor] + offset;
  const float* param = batch.param[tensor] + offset;
  bool aligned = reinterpret_cast<uintptr_t>(shadow) % 16 == 0 &&
                 reinterpret_cast<uintptr_t>(param) % 16 == 0;
  int64_t vector_end = aligned ? limit / 4 : 0;
  for (int64_t j = threadIdx.x; j < vector_end; j += blockDim.x) {
    float4 s = reinterpret_cast<float4*>(shadow)[j];
    float4 p = reinterpret_cast<const float4*>(param)[j];
    s.x = Update(s.x, p.x, alpha);
    s.y = Update(s.y, p.y, alpha);
    s.z = Update(s.z, p.z, alpha);
    s.w = Update(s.w, p.w, alpha);
    reinterpret_cast<float4*>(shadow)[j] = s;
  }
  for (int64_t j = vector_end * 4 + threadIdx.x; j < limit; j += blockDim.x)
    shadow[j] = Update(shadow[j], param[j], alpha);
}
void MultiEMA(std::vector<paddle::Tensor>& shadow,
              const std::vector<paddle::Tensor>& param,
              float alpha) {
  PD_CHECK(shadow.size() == param.size() && !shadow.empty(),
           "Nonempty matching tensor lists required");
  for (size_t base = 0; base < shadow.size(); base += kBatch) {
    EmaBatch batch{};
    batch.count = std::min<size_t>(kBatch, shadow.size() - base);
    int blocks = 0;
    for (int j = 0; j < batch.count; ++j) {
      auto& s = shadow[base + j];
      const auto& p = param[base + j];
      PD_CHECK(s.is_gpu() && p.is_gpu() &&
                   s.type() == paddle::DataType::FLOAT32 &&
                   p.type() == paddle::DataType::FLOAT32,
               "GPU FP32 required");
      PD_CHECK(s.place() == p.place() && s.place() == shadow[0].place(),
               "Same GPU required");
      PD_CHECK(s.shape() == p.shape() && s.is_contiguous() && p.is_contiguous(),
               "Matching contiguous tensors required");
      batch.shadow[j] = s.data<float>();
      batch.param[j] = p.data<float>();
      batch.size[j] = s.numel();
      batch.start[j] = blocks;
      blocks += (s.numel() + kChunk - 1) / kChunk;
    }
    if (blocks)
      EmaKernel<<<blocks, 256, 0, shadow[base].stream()>>>(batch, alpha);
    auto error = cudaGetLastError();
    PD_CHECK(error == cudaSuccess, cudaGetErrorString(error));
  }
}
PD_BUILD_OP(ucast_multi_ema)
    .Inputs({"Shadow@VECTOR", "Param@VECTOR"})
    .Outputs({"Out@VECTOR"})
    .Attrs({"alpha: float"})
    .SetInplaceMap({{"Shadow@VECTOR", "Out@VECTOR"}})
    .SetKernelFn(PD_KERNEL(MultiEMA));

// Muon final parameter update with the original FP32 roundings.
__device__ __forceinline__ float Finish(
    float p, float u, float scale, float decay, float lr) {
  return __fsub_rn(__fmul_rn(p, decay), __fmul_rn(lr, __fmul_rn(u, scale)));
}
__global__ void MuonFinishKernel(
    float* p, const float* u, int64_t n, float scale, float decay, float lr) {
  int64_t vectors = n / 4;
  if ((reinterpret_cast<uintptr_t>(p) % 16) == 0 &&
      (reinterpret_cast<uintptr_t>(u) % 16) == 0) {
    for (int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         j < vectors;
         j += int64_t(blockDim.x) * gridDim.x) {
      float4 a = reinterpret_cast<float4*>(p)[j];
      float4 b = reinterpret_cast<const float4*>(u)[j];
      a.x = Finish(a.x, b.x, scale, decay, lr);
      a.y = Finish(a.y, b.y, scale, decay, lr);
      a.z = Finish(a.z, b.z, scale, decay, lr);
      a.w = Finish(a.w, b.w, scale, decay, lr);
      reinterpret_cast<float4*>(p)[j] = a;
    }
    for (int64_t j =
             vectors * 4 + int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
         j < n;
         j += int64_t(blockDim.x) * gridDim.x)
      p[j] = Finish(p[j], u[j], scale, decay, lr);
  } else {
    for (int64_t j = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; j < n;
         j += int64_t(blockDim.x) * gridDim.x)
      p[j] = Finish(p[j], u[j], scale, decay, lr);
  }
}
void MuonFinish(paddle::Tensor& p,
                const paddle::Tensor& u,
                float scale,
                float decay,
                float lr) {
  PD_CHECK(p.is_gpu() && u.is_gpu() && p.type() == paddle::DataType::FLOAT32 &&
               u.type() == paddle::DataType::FLOAT32,
           "GPU FP32 required");
  PD_CHECK(p.place() == u.place(), "Same GPU required");
  PD_CHECK(p.shape() == u.shape() && p.is_contiguous() && u.is_contiguous(),
           "Matching contiguous tensors required");
  int blocks = std::min<int64_t>((p.numel() + 1023) / 1024, 4096);
  if (blocks)
    MuonFinishKernel<<<blocks, 256, 0, p.stream()>>>(
        p.data<float>(), u.data<float>(), p.numel(), scale, decay, lr);
  auto e = cudaGetLastError();
  PD_CHECK(e == cudaSuccess, cudaGetErrorString(e));
}
PD_BUILD_OP(ucast_muon_finish)
    .Inputs({"Param", "Update"})
    .Outputs({"Out"})
    .Attrs({"scale: float", "decay: float", "lr: float"})
    .SetInplaceMap({{"Param", "Out"}})
    .SetKernelFn(PD_KERNEL(MuonFinish));

// Inference only: combine longitude wrapping, latitude zeros and FP16 cast.
template <typename T>
__global__ void PadNchw(
    const T* x, __half* y, long total, int h, int w, int p) {
  const int oh = h + 2 * p, ow = w + 2 * p;
  for (long i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += blockDim.x * gridDim.x) {
    const int col = i % ow, row = (i / ow) % oh;
    const long nc = i / (long(oh) * ow);
    const int source_row = (row - p + h) % h;
    y[i] = (col >= p && col < w + p)
               ? __float2half_rn(float(x[(nc * h + source_row) * w + col - p]))
               : __float2half_rn(0.0f);
  }
}

std::vector<paddle::Tensor> UcastPadHalf(const paddle::Tensor& x, int p) {
  PD_CHECK(x.is_gpu() && x.is_contiguous(), "Contiguous GPU tensor required");
  PD_CHECK(x.shape().size() == 4 && p >= 0, "NCHW rank 4 required");
  auto d = x.shape();
  int n = d[0], c = d[1], h = d[2], w = d[3];
  PD_CHECK(n > 0 && c > 0 && h > p && w > p,
           "nonempty input and padding smaller than spatial extent required");
  auto shape = std::vector<int64_t>{n, c, h + 2 * p, w + 2 * p};
  auto out = paddle::empty(shape, paddle::DataType::FLOAT16, x.place());
  auto ptr = reinterpret_cast<__half*>(out.data<paddle::float16>());
  long total = long(n) * c * (h + 2 * p) * (w + 2 * p);
  int grid = std::min<long>((total + 255) / 256, 4096);
  if (x.type() == paddle::DataType::FLOAT32) {
    PadNchw<float><<<grid, 256, 0, x.stream()>>>(
        x.data<float>(), ptr, total, h, w, p);
  } else {
    PD_CHECK(x.type() == paddle::DataType::FLOAT16, "only FP16/FP32 supported");
    PadNchw<paddle::float16><<<grid, 256, 0, x.stream()>>>(
        x.data<paddle::float16>(), ptr, total, h, w, p);
  }
  auto error = cudaGetLastError();
  PD_CHECK(error == cudaSuccess, cudaGetErrorString(error));
  return {out};
}

std::vector<std::vector<int64_t>> PadShape(std::vector<int64_t> x, int p) {
  return {{x[0], x[1], x[2] + 2 * p, x[3] + 2 * p}};
}

std::vector<paddle::DataType> HalfDtype(paddle::DataType x) {
  return {paddle::DataType::FLOAT16};
}

PD_BUILD_OP(ucast_fused_padding)
    .Inputs({"X"})
    .Outputs({"Out"})
    .Attrs({"p: int"})
    .SetKernelFn(PD_KERNEL(UcastPadHalf))
    .SetInferShapeFn(PD_INFER_SHAPE(PadShape))
    .SetInferDtypeFn(PD_INFER_DTYPE(HalfDtype));
