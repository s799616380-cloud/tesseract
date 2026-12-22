///////////////////////////////////////////////////////////////////////
// File:        convolve.cpp
// Description: Convolutional layer that stacks the inputs over its rectangle
//              and pulls in random data to fill out-of-input inputs.
//              Output is therefore same size as its input, but deeper.
// Author:      Ray Smith
//
// (C) Copyright 2014, Google Inc.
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

#ifdef HAVE_CONFIG_H
#  include "config_auto.h"
#endif

#include "convolve.h"

#include "networkscratch.h"
#if defined(__aarch64__)
#  include "simddetect.h"
#  include <arm_neon.h>
#  include <cstring>
#  include <vector>
#endif
#include "serialis.h"

namespace tesseract {

Convolve::Convolve(const std::string &name, int ni, int half_x, int half_y)
    : Network(NT_CONVOLVE, name, ni, ni * (2 * half_x + 1) * (2 * half_y + 1))
    , half_x_(half_x)
    , half_y_(half_y) {}

// Writes to the given file. Returns false in case of error.
bool Convolve::Serialize(TFile *fp) const {
  return Network::Serialize(fp) && fp->Serialize(&half_x_) && fp->Serialize(&half_y_);
}

// Reads from the given file. Returns false in case of error.
bool Convolve::DeSerialize(TFile *fp) {
  if (!fp->DeSerialize(&half_x_)) {
    return false;
  }
  if (!fp->DeSerialize(&half_y_)) {
    return false;
  }
  no_ = ni_ * (2 * half_x_ + 1) * (2 * half_y_ + 1);
  return true;
}

// Runs forward propagation of activations on the input line.
// See NetworkCpp for a detailed discussion of the arguments.
void Convolve::Forward(bool debug, const NetworkIO &input, const TransposedArray *input_transpose,
                       NetworkScratch *scratch, NetworkIO *output) {
  output->Resize(input, no_);
  int y_scale = 2 * half_y_ + 1;
#if defined(__aarch64__)
  if (ForwardPatches3x3NEON(input, output)) {
#  ifndef GRAPHICS_DISABLED
    if (debug) {
      DisplayForward(*output);
    }
#  endif
    return;
  }
#endif
  StrideMap::Index dest_index(output->stride_map());
  do {
    // Stack x_scale groups of y_scale * ni_ inputs together.
    int t = dest_index.t();
    int out_ix = 0;
    for (int x = -half_x_; x <= half_x_; ++x, out_ix += y_scale * ni_) {
      StrideMap::Index x_index(dest_index);
      if (!x_index.AddOffset(x, FD_WIDTH)) {
        // This x is outside the image.
        output->Randomize(t, out_ix, y_scale * ni_, randomizer_);
      } else {
        int out_iy = out_ix;
        for (int y = -half_y_; y <= half_y_; ++y, out_iy += ni_) {
          StrideMap::Index y_index(x_index);
          if (!y_index.AddOffset(y, FD_HEIGHT)) {
            // This y is outside the image.
            output->Randomize(t, out_iy, ni_, randomizer_);
          } else {
            output->CopyTimeStepGeneral(t, out_iy, ni_, input, y_index.t(), 0);
          }
        }
      }
    }
  } while (dest_index.Increment());
#ifndef GRAPHICS_DISABLED
  if (debug) {
    DisplayForward(*output);
  }
#endif
}

#if defined(__aarch64__)
// aarch64 fast path for the usual first layer (1 int8 channel, 3x3 window).
// Each output timestep is the 3x3 patch in x-major order:
//   (x-1: y-1,y,y+1), (x: y-1,y,y+1), (x+1: y-1,y,y+1).
// vst3 interleaves the three input rows y-1,y,y+1 into column triples, so
// the patch of an interior pixel is the 9 contiguous bytes starting at its
// left column. Border pixels run the generic code in the same timestep
// order, so the random fill of out-of-image cells is unchanged and the
// output is bit-identical.
void Convolve::BorderPatch(const NetworkIO &input, const StrideMap::Index &dest_index,
                           NetworkIO *output) {
  const int y_scale = 2 * half_y_ + 1;
  const int t = dest_index.t();
  int out_ix = 0;
  for (int x = -half_x_; x <= half_x_; ++x, out_ix += y_scale * ni_) {
    StrideMap::Index x_index(dest_index);
    if (!x_index.AddOffset(x, FD_WIDTH)) {
      output->Randomize(t, out_ix, y_scale * ni_, randomizer_);
    } else {
      int out_iy = out_ix;
      for (int y = -half_y_; y <= half_y_; ++y, out_iy += ni_) {
        StrideMap::Index y_index(x_index);
        if (!y_index.AddOffset(y, FD_HEIGHT)) {
          output->Randomize(t, out_iy, ni_, randomizer_);
        } else {
          output->CopyTimeStepGeneral(t, out_iy, ni_, input, y_index.t(), 0);
        }
      }
    }
  }
}

bool Convolve::ForwardPatches3x3NEON(const NetworkIO &input, NetworkIO *output) {
  if (ni_ != 1 || half_x_ != 1 || half_y_ != 1 || !input.int_mode() ||
      !SIMDDetect::IsArmOptEnabled()) {
    return false;
  }
  const StrideMap &map = input.stride_map();
  const int h = map.Size(FD_HEIGHT);
  const int w = map.Size(FD_WIDTH);
  if (map.Size(FD_BATCH) != 1 || h < 3 || w < 3 || input.Width() != h * w) {
    return false;
  }
  // Timesteps must be the plain row-major y * w + x.
  if (StrideMap::Index(map, 0, 0, 1).t() != 1 || StrideMap::Index(map, 0, 1, 0).t() != w ||
      StrideMap::Index(map, 0, h - 1, w - 1).t() != h * w - 1) {
    return false;
  }
  // Compact copy of the single input channel.
  std::vector<int8_t> img(static_cast<size_t>(h) * w);
  for (int t = 0; t < h * w; ++t) {
    img[t] = input.i(t)[0];
  }
  // Column triples (rows y-1, y, y+1) of the current row, plus slack.
  std::vector<int8_t> cols(static_cast<size_t>(3) * w + 48);
  const StrideMap &out_map = output->stride_map();
  for (int y = 0; y < h; ++y) {
    const bool interior_row = y > 0 && y < h - 1;
    if (interior_row) {
      const int8_t *r0 = &img[static_cast<size_t>(y - 1) * w];
      const int8_t *r1 = r0 + w;
      const int8_t *r2 = r1 + w;
      int x = 0;
      for (; x + 16 <= w; x += 16) {
        int8x16x3_t v;
        v.val[0] = vld1q_s8(r0 + x);
        v.val[1] = vld1q_s8(r1 + x);
        v.val[2] = vld1q_s8(r2 + x);
        vst3q_s8(&cols[static_cast<size_t>(3) * x], v);
      }
      for (; x < w; ++x) {
        cols[3 * x] = r0[x];
        cols[3 * x + 1] = r1[x];
        cols[3 * x + 2] = r2[x];
      }
    }
    for (int x = 0; x < w; ++x) {
      const int t = y * w + x;
      if (!interior_row || x == 0 || x == w - 1) {
        BorderPatch(input, StrideMap::Index(out_map, 0, y, x), output);
        continue;
      }
      // 9 bytes: one 8-byte NEON copy plus the last byte.
      const int8_t *src = &cols[static_cast<size_t>(3) * (x - 1)];
      int8_t *dst = output->mutable_i(t);
      vst1_s8(dst, vld1_s8(src));
      dst[8] = src[8];
    }
  }
  return true;
}
#endif

// Runs backward propagation of errors on the deltas line.
// See NetworkCpp for a detailed discussion of the arguments.
bool Convolve::Backward(bool debug, const NetworkIO &fwd_deltas, NetworkScratch *scratch,
                        NetworkIO *back_deltas) {
  back_deltas->Resize(fwd_deltas, ni_);
  NetworkScratch::IO delta_sum;
  delta_sum.ResizeFloat(fwd_deltas, ni_, scratch);
  delta_sum->Zero();
  int y_scale = 2 * half_y_ + 1;
  StrideMap::Index src_index(fwd_deltas.stride_map());
  do {
    // Stack x_scale groups of y_scale * ni_ inputs together.
    int t = src_index.t();
    int out_ix = 0;
    for (int x = -half_x_; x <= half_x_; ++x, out_ix += y_scale * ni_) {
      StrideMap::Index x_index(src_index);
      if (x_index.AddOffset(x, FD_WIDTH)) {
        int out_iy = out_ix;
        for (int y = -half_y_; y <= half_y_; ++y, out_iy += ni_) {
          StrideMap::Index y_index(x_index);
          if (y_index.AddOffset(y, FD_HEIGHT)) {
            fwd_deltas.AddTimeStepPart(t, out_iy, ni_, delta_sum->f(y_index.t()));
          }
        }
      }
    }
  } while (src_index.Increment());
  back_deltas->CopyAll(*delta_sum);
  return true;
}

} // namespace tesseract.
