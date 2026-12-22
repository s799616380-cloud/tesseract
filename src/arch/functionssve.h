///////////////////////////////////////////////////////////////////////
// File:        functionssve.h
// Description: SVE kernels for LSTM activations and int8 quantization
//              (aarch64 only). Implemented in functionssve.cpp, which is
//              compiled with +sve; callers must check
//              SIMDDetect::IsSVEAvailable() first.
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

#ifndef TESSERACT_ARCH_FUNCTIONSSVE_H_
#define TESSERACT_ARCH_FUNCTIONSSVE_H_

#include "tesstypes.h"

#include <cstdint>

#if defined(__aarch64__) && defined(FAST_FLOAT)
#  define TESS_SVE_FUNCS 1

namespace tesseract {

// In-place Tanh / Logistic with the same table interpolation as functions.h.
void TanhInplaceSVE(int n, float *inout);
void LogisticInplaceSVE(int n, float *inout);
// out[i] = Tanh(u[i]) * v[i].
void TanhMultiplySVE(const float *u, const float *v, int n, float *out);
// out[i] = clip(IntCastRounded(in[i] * 127), -127, 127).
void QuantizeInt8SVE(const float *in, int n, int8_t *out);

} // namespace tesseract

#endif // __aarch64__ && FAST_FLOAT

#endif // TESSERACT_ARCH_FUNCTIONSSVE_H_
