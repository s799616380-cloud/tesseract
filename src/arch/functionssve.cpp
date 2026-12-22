///////////////////////////////////////////////////////////////////////
// File:        functionssve.cpp
// Description: SVE kernels for LSTM activations and int8 quantization.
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


#include "tesstypes.h"

#if defined(__aarch64__) && defined(__ARM_FEATURE_SVE) && defined(FAST_FLOAT)
#  include "dotproduct.h"
#  include "functions.h"
#  include <arm_sve.h>

namespace tesseract {

template <bool logistic>
static inline svfloat32_t Activate(svbool_t pg, svfloat32_t x) {
  const float *table = logistic ? LogisticTable : TanhTable;
  const auto negative = svcmplt_n_f32(pg, x, 0.0f);
  const auto mag = svabs_f32_x(pg, x);
  // Exclude saturated values before scaling, conversion and both gathers.
  const auto valid = svcmplt_n_f32(pg, mag, (kTableSize - 1) / kScaleFactor);
  const auto scaled = svmul_n_f32_z(valid, mag, kScaleFactor);
  const auto idx = svcvt_u32_f32_x(pg, scaled);
  const auto lo = svld1_gather_u32index_f32(valid, table, idx);
  const auto hi = svld1_gather_u32index_f32(valid, table + 1, idx);
  const auto fraction = svsub_f32_x(pg, scaled, svcvt_f32_u32_x(pg, idx));
  const auto interp = svmla_f32_x(pg, lo, svsub_f32_x(pg, hi, lo), fraction);
  const auto value = svsel_f32(valid, interp, svdup_n_f32(1.0f));
  return logistic ? svsubr_n_f32_m(negative, value, 1.0f)
                  : svneg_f32_m(value, negative, value);
}

template <bool logistic>
static void ActivateVector(int n, const float *in, float *out) {
  const int w = static_cast<int>(svcntw());
  int i = 0;
  // Issue two independent lookups to overlap gather latency.
  for (; n - i >= 2 * w; i += 2 * w) {
    const auto p = svptrue_b32();
    const auto a = Activate<logistic>(p, svld1_f32(p, in + i));
    const auto b = Activate<logistic>(p, svld1_f32(p, in + i + w));
    svst1_f32(p, out + i, a);
    svst1_f32(p, out + i + w, b);
  }
  for (; i < n; i += w) {
    const auto p = svwhilelt_b32(i, n);
    svst1_f32(p, out + i, Activate<logistic>(p, svld1_f32(p, in + i)));
  }
}

void TanhVectorSVE(int n, const float *in, float *out) {
  ActivateVector<false>(n, in, out);
}

void LogisticVectorSVE(int n, const float *in, float *out) {
  ActivateVector<true>(n, in, out);
}

static inline svint32_t Quantize(svbool_t pg, const float *in) {
  const auto y = svmul_n_f32_x(pg, svld1_f32(pg, in), 127.0f);
  const auto mag = svminnm_n_f32_x(pg, svabs_f32_x(pg, y), 127.0f);
  const auto q = svcvt_s32_f32_x(pg, svadd_n_f32_x(pg, mag, 0.5f));
  return svneg_s32_m(q, svcmplt_n_f32(pg, y, 0.0f), q);
}

void FloatToInt8VectorSVE(int n, const float *in, int8_t *out) {
  const int w = static_cast<int>(svcntw());
  int i = 0;
  for (; n - i >= 4 * w; i += 4 * w) {
    const auto p = svptrue_b32();
    // Keep the low halfword, then the low byte, in input order.
    const auto a = svuzp1_s16(svreinterpret_s16(Quantize(p, in + i)),
                              svreinterpret_s16(Quantize(p, in + i + w)));
    const auto b = svuzp1_s16(svreinterpret_s16(Quantize(p, in + i + 2 * w)),
                              svreinterpret_s16(Quantize(p, in + i + 3 * w)));
    svst1_s8(svptrue_b8(), out + i, svuzp1_s8(svreinterpret_s8(a), svreinterpret_s8(b)));
  }
  for (; i < n; i += w) {
    const auto p = svwhilelt_b32(i, n);
    svst1b_s32(p, out + i, Quantize(p, in + i));
  }
}

} // namespace tesseract
#endif
