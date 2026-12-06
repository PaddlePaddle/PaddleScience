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

// Inference only: combine longitude wrapping, latitude zeros and FP16 cast.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <vector>

#include "paddle/extension.h"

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
