///////////////////////////////////////////////////////////////////////
// File:        intsimdmatrixi8mm.h
// Description: aarch64 helpers that split an int8 LSTM gate product into an
//              input part, computed for all timesteps at once with the
//              Armv8.6 int8 matrix-multiply extension (SMMLA), and a
//              recurrent part computed per timestep with SDOT.
//
// Both helpers use the IntSimdMatrix NEON weight layout (groups of 8 outputs,
// 8x8 int8 blocks, then 8 bias weights), so no extra weight copy is needed.
// All sums are exact int32, so v = (sum_input + sum_recurrent + 127*bias) *
// scale is bit-identical to the single matrix-vector product.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
///////////////////////////////////////////////////////////////////////

#ifndef TESSERACT_ARCH_INTSIMDMATRIXI8MM_H_
#define TESSERACT_ARCH_INTSIMDMATRIXI8MM_H_

#include "tesstypes.h"

#include <cstdint>

#if defined(__aarch64__)

namespace tesseract {

// For num_t input rows u[t * u_stride ...], computes the int32 partial
// products of the first in_blocks*8 inputs with every output of the shaped
// weight matrix wi (num_out x num_in, NEON layout):
//   out[t * out_stride + o] = sum_{j < 8*in_blocks} w[o][j] * u_t[j]
// out_stride must be >= num_out rounded up to 8. Uses SMMLA (needs i8mm).
void InputPartialProductsI8MM(int num_out, int num_in, const int8_t *wi, int in_blocks,
                              const int8_t *u, int u_stride, int num_t, int32_t *out,
                              int out_stride);

// Completes one timestep: adds the products of the remaining inputs
// (blocks in_blocks.. of u), the bias and the precomputed partial sums pre[],
// then scales: v[o] = (pre[o] + sum_{j >= 8*in_blocks} w[o][j]*u[j]
// + 127*bias[o]) * scales[o]. Uses SDOT (needs dotprod).
void MatrixDotVectorWithPartialDot(int num_out, int num_in, const int8_t *wi,
                                   const TFloat *scales, int in_blocks, const int32_t *pre,
                                   const int8_t *u, TFloat *v);

} // namespace tesseract

#endif // __aarch64__

#endif // TESSERACT_ARCH_INTSIMDMATRIXI8MM_H_
