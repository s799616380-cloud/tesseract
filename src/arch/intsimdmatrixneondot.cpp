///////////////////////////////////////////////////////////////////////
// File:        intsimdmatrixneondot.cpp
// Description: matrix-vector product for 8-bit data on aarch64 using the
//              Armv8.2 dot-product extension (SDOT).
//
// Uses exactly the same weight layout and IntSimdMatrix parameters as
// intsimdmatrixneon.cpp, so IntSimdMatrix::Init() is unchanged. Each SDOT
// accumulates four int8 x int8 products into one int32 lane, replacing the
// vmull_s8 + vpaddl + vpadd reduction tree of the plain NEON kernel.
// All arithmetic is exact int32, so results are bit-identical to the NEON
// kernel.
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

#if defined(__aarch64__)

#  include "intsimdmatrix.h"
#  include "intsimdmatrixi8mm.h"
#  include "tesstypes.h"

#  include <arm_neon.h>
#  include <cstdint>

#  if !defined(__ARM_FEATURE_DOTPROD)
#    error "intsimdmatrixneondot.cpp must be compiled with +dotprod"
#  endif

namespace tesseract {

// Must match intsimdmatrixneon.cpp: the weights are shaped by these values.
constexpr int kNumOutputsPerRegister = 8;
constexpr int kMaxOutputRegisters = 1;
constexpr int kNumInputsPerRegister = 8;
constexpr int kNumInputsPerGroup = 8;

// Computes N=8 results of v = Wu. For each block of 8 inputs the weights are
// laid out as 8 outputs x 8 inputs (64 bytes), followed after all blocks by
// 8 bias weights. u is zero-padded to a multiple of 8.
//
// With u8 = {u0..u7, u0..u7} and w01 = {w0,0..7, w1,0..7}:
//   vdotq_s32(acc, w01, u8) adds
//   {w0[0..3].u[0..3], w0[4..7].u[4..7], w1[0..3].u[0..3], w1[4..7].u[4..7]}
// so one pairwise add at the end yields the output sums.
static inline void PartialMatrixDotVector8Dot(const int8_t *__restrict wi,
                                              const TFloat *__restrict scales,
                                              const int8_t *__restrict u, int num_in,
                                              TFloat *__restrict v, int num_out,
                                              const int32_t *__restrict init = nullptr) {
  int32x4_t acc01 = vdupq_n_s32(0);
  int32x4_t acc23 = vdupq_n_s32(0);
  int32x4_t acc45 = vdupq_n_s32(0);
  int32x4_t acc67 = vdupq_n_s32(0);
  // Second accumulator set to break the SDOT dependency chains.
  int32x4_t bcc01 = vdupq_n_s32(0);
  int32x4_t bcc23 = vdupq_n_s32(0);
  int32x4_t bcc45 = vdupq_n_s32(0);
  int32x4_t bcc67 = vdupq_n_s32(0);

  int j = 0;
  for (; j + 16 <= num_in; j += 16) {
    const int8x16_t u16 = vld1q_s8(u);
    const int8x16_t ua = vcombine_s8(vget_low_s8(u16), vget_low_s8(u16));
    const int8x16_t ub = vcombine_s8(vget_high_s8(u16), vget_high_s8(u16));
    acc01 = vdotq_s32(acc01, vld1q_s8(wi), ua);
    acc23 = vdotq_s32(acc23, vld1q_s8(wi + 16), ua);
    acc45 = vdotq_s32(acc45, vld1q_s8(wi + 32), ua);
    acc67 = vdotq_s32(acc67, vld1q_s8(wi + 48), ua);
    bcc01 = vdotq_s32(bcc01, vld1q_s8(wi + 64), ub);
    bcc23 = vdotq_s32(bcc23, vld1q_s8(wi + 80), ub);
    bcc45 = vdotq_s32(bcc45, vld1q_s8(wi + 96), ub);
    bcc67 = vdotq_s32(bcc67, vld1q_s8(wi + 112), ub);
    u += 16;
    wi += 128;
  }
  for (; j < num_in; j += 8) {
    const int8x8_t u8 = vld1_s8(u);
    const int8x16_t ua = vcombine_s8(u8, u8);
    acc01 = vdotq_s32(acc01, vld1q_s8(wi), ua);
    acc23 = vdotq_s32(acc23, vld1q_s8(wi + 16), ua);
    acc45 = vdotq_s32(acc45, vld1q_s8(wi + 32), ua);
    acc67 = vdotq_s32(acc67, vld1q_s8(wi + 48), ua);
    u += 8;
    wi += 64;
  }
  acc01 = vaddq_s32(acc01, bcc01);
  acc23 = vaddq_s32(acc23, bcc23);
  acc45 = vaddq_s32(acc45, bcc45);
  acc67 = vaddq_s32(acc67, bcc67);

  int32x4_t result0123 = vpaddq_s32(acc01, acc23);
  int32x4_t result4567 = vpaddq_s32(acc45, acc67);

  // Bias handling identical to intsimdmatrixneon.cpp.
  const int8x8_t bias_scale = vdup_n_s8(127);
  const int8x8_t bias = vld1_s8(wi);
  const int16x8_t scaled_bias = vmull_s8(bias, bias_scale);
  result0123 = vaddw_s16(result0123, vget_low_s16(scaled_bias));
  result4567 = vaddw_s16(result4567, vget_high_s16(scaled_bias));
  if (init != nullptr) {
    // Input-part sums precomputed by InputPartialProductsI8MM (exact int32).
    result0123 = vaddq_s32(result0123, vld1q_s32(init));
    result4567 = vaddq_s32(result4567, vld1q_s32(init + 4));
  }

#if defined(FAST_FLOAT)
  if (num_out == 8) {
    // int32 -> float and scale, as the scalar r[i] * scales[i] below.
    vst1q_f32(v, vmulq_f32(vcvtq_f32_s32(result0123), vld1q_f32(scales)));
    vst1q_f32(v + 4, vmulq_f32(vcvtq_f32_s32(result4567), vld1q_f32(scales + 4)));
    return;
  }
#endif
  int32_t r[8];
  vst1q_s32(r, result0123);
  vst1q_s32(r + 4, result4567);
  for (int i = 0; i < num_out; ++i) {
    v[i] = r[i] * scales[i];
  }
}

static void matrixDotVectorDot(int dim1, int dim2, const int8_t *wi, const TFloat *scales,
                               const int8_t *u, TFloat *v) {
  const int num_out = dim1;
  const int num_in = dim2 - 1;
  const int rounded_num_in = IntSimdMatrix::Roundup(num_in, kNumInputsPerGroup);
  const int group_size = kNumOutputsPerRegister * kMaxOutputRegisters;
  int output = 0;
  const int w_step = (rounded_num_in + 1) * group_size;

  for (; output + group_size <= num_out; output += group_size) {
    PartialMatrixDotVector8Dot(wi, scales, u, rounded_num_in, v, kNumOutputsPerRegister);
    wi += w_step;
    scales += group_size;
    v += group_size;
  }
  if (output < num_out) {
    PartialMatrixDotVector8Dot(wi, scales, u, rounded_num_in, v,
                               num_out & (kNumOutputsPerRegister - 1));
  }
}

void MatrixDotVectorWithPartialDot(int num_out, int num_in, const int8_t *wi,
                                   const TFloat *scales, int in_blocks, const int32_t *pre,
                                   const int8_t *u, TFloat *v) {
  const int rounded_num_in = IntSimdMatrix::Roundup(num_in, kNumInputsPerGroup);
  const int group_size = kNumOutputsPerRegister * kMaxOutputRegisters;
  const int w_step = (rounded_num_in + 1) * group_size;
  const int skip = in_blocks * kNumInputsPerGroup;
  // Start each group at block in_blocks; the bias follows the last block.
  const int8_t *wg = wi + skip * group_size;
  const int8_t *ur = u + skip;
  const int rest = rounded_num_in - skip;
  int output = 0;
  for (; output + group_size <= num_out; output += group_size) {
    PartialMatrixDotVector8Dot(wg, scales, ur, rest, v, kNumOutputsPerRegister, pre);
    wg += w_step;
    scales += group_size;
    v += group_size;
    pre += group_size;
  }
  if (output < num_out) {
    PartialMatrixDotVector8Dot(wg, scales, ur, rest, v, num_out & (kNumOutputsPerRegister - 1),
                               pre);
  }
}

const IntSimdMatrix IntSimdMatrix::intSimdMatrixNEONDOT = {
    // Function.
    matrixDotVectorDot,
    // Number of 32 bit outputs held in each register.
    kNumOutputsPerRegister,
    // Maximum number of registers that we will use to hold outputs.
    kMaxOutputRegisters,
    // Number of 8 bit inputs in the inputs register.
    kNumInputsPerRegister,
    // Number of inputs in each weight group.
    kNumInputsPerGroup
};

} // namespace tesseract.

#endif /* __aarch64__ */
