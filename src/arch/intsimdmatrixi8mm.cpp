///////////////////////////////////////////////////////////////////////
// File:        intsimdmatrixi8mm.cpp
// Description: SMMLA (Armv8.6 int8 matrix multiply) kernel for the input
//              part of the LSTM gate products, batched over timesteps.
//
// The NEON weight layout already stores, for each block of 8 inputs, the
// 8x8 int8 weights of a group of 8 outputs row by row, so 16 consecutive
// bytes are exactly the 2x8 left operand of SMMLA (two output rows). Two
// timesteps' 8 inputs form the 8x2 right operand, and one SMMLA yields the
// 2 outputs x 2 timesteps int32 tile. Processing 8 timesteps per weight load
// uses each weight byte 8 times instead of once (matrix-vector with SDOT).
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

#  include "intsimdmatrixi8mm.h"

#  include <arm_neon.h>
#  include <algorithm>
#  include <cstddef>
#  include <vector>

#  if !defined(__ARM_FEATURE_MATMUL_INT8)
#    error "intsimdmatrixi8mm.cpp must be compiled with +i8mm"
#  endif

namespace tesseract {

// Stores up to 8 timesteps x 8 outputs held in the SMMLA tiles c[p][q]
// (p: output pair 0..3, q: timestep pair 0..3). Each tile is
// {o(2p) t(2q), o(2p) t(2q+1), o(2p+1) t(2q), o(2p+1) t(2q+1)}.
static inline void StoreTiles(const int32x4_t c[4][4], int nt, int32_t *out, int out_stride) {
  for (int k = 0; k < nt; ++k) {
    const int q = k >> 1;
    int32_t *row = out + static_cast<ptrdiff_t>(k) * out_stride;
    if ((k & 1) == 0) {
      vst1q_s32(row, vuzp1q_s32(c[0][q], c[1][q]));
      vst1q_s32(row + 4, vuzp1q_s32(c[2][q], c[3][q]));
    } else {
      vst1q_s32(row, vuzp2q_s32(c[0][q], c[1][q]));
      vst1q_s32(row + 4, vuzp2q_s32(c[2][q], c[3][q]));
    }
  }
}

void InputPartialProductsI8MM(int num_out, int num_in, const int8_t *wi, int in_blocks,
                              const int8_t *u, int u_stride, int num_t, int32_t *out,
                              int out_stride) {
  const int rounded_num_in = (num_in + 7) & ~7;
  const ptrdiff_t w_step = static_cast<ptrdiff_t>(rounded_num_in + 1) * 8;
  const int groups = (num_out + 7) / 8;
  // Missing timesteps of a partial tile read zeros.
  std::vector<int8_t> zeros(static_cast<size_t>(in_blocks) * 8, 0);
  // Output groups outer: one group's weights (in_blocks x 64 bytes) stay in L1
  // while all timesteps stream past; each weight load feeds 8 timesteps.
  for (int g = 0; g < groups; ++g) {
    const int8_t *wg = wi + g * w_step;
    for (int t = 0; t < num_t; t += 8) {
      const int nt = std::min(8, num_t - t);
      const int8_t *r[8];
      for (int k = 0; k < 8; ++k) {
        r[k] = k < nt ? u + static_cast<ptrdiff_t>(t + k) * u_stride : zeros.data();
      }
      int32x4_t c[4][4];
      for (auto &cp : c) {
        for (auto &cq : cp) {
          cq = vdupq_n_s32(0);
        }
      }
      for (int b = 0; b < in_blocks; ++b) {
        const int8_t *wb = wg + b * 64;
        int8x16_t x[4];
        for (int q = 0; q < 4; ++q) {
          x[q] = vcombine_s8(vld1_s8(r[2 * q] + b * 8), vld1_s8(r[2 * q + 1] + b * 8));
        }
        for (int p = 0; p < 4; ++p) {
          const int8x16_t w = vld1q_s8(wb + 16 * p);
          for (int q = 0; q < 4; ++q) {
            c[p][q] = vmmlaq_s32(c[p][q], w, x[q]);
          }
        }
      }
      StoreTiles(c, nt, out + static_cast<ptrdiff_t>(t) * out_stride + g * 8, out_stride);
    }
  }
}

} // namespace tesseract

#endif // __aarch64__
