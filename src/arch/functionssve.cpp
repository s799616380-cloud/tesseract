///////////////////////////////////////////////////////////////////////
// File:        functionssve.cpp
// Description: SVE kernels for LSTM activations and int8 quantization.
//
// Tanh/Logistic use SVE gather loads for the lookup-table interpolation in
// functions.h, which plain NEON cannot vectorize (no gather). Every lane
// performs the same IEEE operations as the scalar code (x*256, FCVTZU, the
// same fused multiply-add for the interpolation, the same negation), so the
// results are bit-identical.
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

#include "functionssve.h"

#if defined(TESS_SVE_FUNCS)

#  include "functions.h"

#  include <arm_sve.h>

#  if !defined(__ARM_FEATURE_SVE)
#    error "functionssve.cpp must be compiled with +sve"
#  endif

namespace tesseract {

// Table interpolation for already-scaled xs (the scalar code's `x *= kScaleFactor`).
// Lanes whose index is out of the table return 1, like the scalar code.
static inline svfloat32_t TableInterp(svbool_t pg, const float *table, svfloat32_t xs) {
  const svuint32_t idx = svcvt_u32_f32_x(pg, xs);                   // FCVTZU, saturating
  const svbool_t in = svcmple_n_u32(pg, idx, kTableSize - 2);        // index < kTableSize - 1
  const svfloat32_t i0 = svld1_gather_u32index_f32(in, table, idx);
  const svfloat32_t i1 = svld1_gather_u32index_f32(in, table+1, idx);
  const svfloat32_t d = svsub_f32_x(pg, xs, svcvt_f32_u32_x(pg, idx)); // x - index
  const svfloat32_t diff = svsub_f32_x(pg, i1, i0);                    // i1 - i0
  const svfloat32_t r = svmla_f32_x(pg, i0, diff, d);                  // i0 + diff * d (fused)
  return svsel_f32(in, r, svdup_n_f32(1.0f));
}

// Scaled magnitude as the scalar code computes it: x * 256, negated for x < 0.
static inline svfloat32_t ScaledMagnitude(svbool_t pg, svbool_t neg, svfloat32_t x) {
  const svfloat32_t xs = svmul_n_f32_x(pg, x, kScaleFactor);
  return svabs_f32_x(pg,xs);
}

static inline svfloat32_t TanhSVE(svbool_t pg, svfloat32_t x) {
  const svbool_t neg = svcmplt_n_f32(pg, x, 0.0f);
  const svfloat32_t r = TableInterp(pg, TanhTable, ScaledMagnitude(pg, neg, x));
  return svneg_f32_m(r, neg, r); // -Tanh(-x) for x < 0
}

static inline svfloat32_t LogisticSVE(svbool_t pg, svfloat32_t x) {
  const svbool_t neg = svcmplt_n_f32(pg, x, 0.0f);
  const svfloat32_t r = TableInterp(pg, LogisticTable, ScaledMagnitude(pg, neg, x));
  return svsubr_n_f32_m(neg, r, 1.0f); // 1 - Logistic(-x) for x < 0
}

void TanhInplaceSVE(int n, float *inout) {
  int i=0;
  const int w=svcntw();
  for(;i+2*w<=n;i+=2*w){
    auto p=svptrue_b32();
    auto a=svld1(p,inout+i), b=svld1(p,inout+i+w);
    auto x=TanhSVE(p,a), y=TanhSVE(p,b);
    svst1(p,inout+i,x);
    svst1(p,inout+i+w,y);
  }
  for (; i < n; i += static_cast<int>(svcntw())) {
    const svbool_t pg = svwhilelt_b32(i, n);
    svst1_f32(pg, inout + i, TanhSVE(pg, svld1_f32(pg, inout + i)));
  }
}

void LogisticInplaceSVE(int n, float *inout) {
  int i=0;
  const int w=svcntw();
  for(;i+2*w<=n;i+=2*w){
    auto p=svptrue_b32();
    auto a=svld1(p,inout+i), b=svld1(p,inout+i+w);
    auto x=LogisticSVE(p,a), y=LogisticSVE(p,b);
    svst1(p,inout+i,x);
    svst1(p,inout+i+w,y);
  }
  for (; i < n; i += static_cast<int>(svcntw())) {
    const svbool_t pg = svwhilelt_b32(i, n);
    svst1_f32(pg, inout + i, LogisticSVE(pg, svld1_f32(pg, inout + i)));
  }
}

void TanhMultiplySVE(const float *u, const float *v, int n, float *out) {
  for (int i = 0; i < n; i += static_cast<int>(svcntw())) {
    const svbool_t pg = svwhilelt_b32(i, n);
    const svfloat32_t t = TanhSVE(pg, svld1_f32(pg, u + i));
    svst1_f32(pg, out + i, svmul_f32_x(pg, t, svld1_f32(pg, v + i)));
  }
}

// Scalar reference: ClipToRange(IntCastRounded(x * INT8_MAX), -INT8_MAX, INT8_MAX), with
// IntCastRounded(y) = y >= 0 ? int(y + 0.5f) : -int(-y + 0.5f). No fused ops.
void QuantizeInt8SVE(const float *in, int n, int8_t *out) {

  int i=0;
  const int w=svcntw();
  for(;i+4*w<=n;i+=4*w){
    auto p=svptrue_b32();
    auto cv=[&](const float *x){
      auto y=svmul_n_f32_x(p,svld1_f32(p,x),127.f);
      auto mag=svadd_n_f32_x(p,svabs_f32_x(p,y),0.5f);
      auto q=svmin_n_s32_x(p,svcvt_s32_f32_x(p,mag),127);
      return svreinterpret_s16(svneg_s32_m(q,svcmplt_n_f32(p,y,0.f),q));
    };
    auto a=svuzp1_s16(cv(in+i),cv(in+i+w));
    auto b=svuzp1_s16(cv(in+i+2*w),cv(in+i+3*w));
    svst1_s8(svptrue_b8(),out+i,svuzp1_s8(svreinterpret_s8(a),svreinterpret_s8(b)));
  }
  for (; i < n; i += static_cast<int>(svcntw())) {
    const svbool_t pg = svwhilelt_b32(i, n);
    const svfloat32_t y = svmul_n_f32_x(pg, svld1_f32(pg, in + i), 127.0f);
    const svbool_t neg = svcmplt_n_f32(pg, y, 0.0f);
    const svfloat32_t mag = svadd_n_f32_x(pg, svabs_f32_x(pg, y), 0.5f); // |y| + 0.5
    svint32_t q = svcvt_s32_f32_x(pg, mag);                               // FCVTZS
    q = svneg_s32_m(q, neg, q);
    q = svmax_n_s32_x(pg, svmin_n_s32_x(pg, q, 127), -127);
    svst1b_s32(pg, out + i, q);
  }
}

} // namespace tesseract

#endif // TESS_SVE_FUNCS
