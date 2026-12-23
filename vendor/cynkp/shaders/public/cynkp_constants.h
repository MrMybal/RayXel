// Copyright (c) 2026 CyNKP Contributors
// SPDX-License-Identifier: MIT
//
// Constants shared by the C++ reference and the Slang shaders of CyNKP: the single source of the
// values both sides must agree on. Plain preprocessor macros, so that this one file is included
// as is by C++ (cynkp/core/types.hpp) and by Slang (#include "cynkp_constants.h").

#ifndef CYNKP_CONSTANTS_H
#define CYNKP_CONSTANTS_H

// KPN network interface
#define CYNKP_KPN_INPUT_DIM   32   // features per pixel (multiple of 16: no padding)
#define CYNKP_KPN_OUTPUT_DIM  12   // 9 kernel logits + alpha + gamma + extra
#define CYNKP_KPN_KERNEL_TAPS 9    // 3x3 softmax kernel

// Temporal history
#define CYNKP_HISTORY_MAX_LEN          32.0f // accumulated length clamp
#define CYNKP_HISTORY_LEN_NORM         16.0f // feature 20 = min(histLen / 16, 1)
#define CYNKP_HISTORY_MIN_TEMPORAL_LEN 4.0f  // shorter history: A-Trous guide = spatial variance

// Depth at or beyond this fraction of the camera far plane is sky: no virtual specular motion.
#define CYNKP_SKY_DEPTH_FRACTION 0.9f

// Karis inverse: luminance is clamped below 1 before 1 / (1 - l), which caps the reconstructed
// HDR luminance at l / (1 - l) = 1999 (about 11 stops above 1.0) and keeps it finite.
#define CYNKP_KARIS_MAX_LUMA 0.9995f

// Invalid inputs. A value that is not finite must never reach the history, which would keep and
// spread it: radiance is clamped to [0, MAX_RADIANCE] (NaN = 0), depth and specular hit distance to
// MAX_DISTANCE (an infinite sky is allowed), both far above real data and far below the overflow
// of the filters. A motion vector that is not finite becomes NO_MOTION_UV, which always leaves the
// previous frame: the pixel restarts without history.
#define CYNKP_MAX_RADIANCE 1e30f
#define CYNKP_MAX_DISTANCE 1e20f
#define CYNKP_NO_MOTION_UV 4.0f

// Specialization constant 1 of the kernels that reproject and filter: the channel they are built for
#define CYNKP_CHANNEL_DYNAMIC 0u  // chosen by the push constants
#define CYNKP_CHANNEL_UPSCALE 1u  // mode 1
#define CYNKP_CHANNEL_DIFFUSE 2u  // modes 2 and 3, primary channel
#define CYNKP_CHANNEL_SPECULAR 3u // modes 2 and 3

// remodulate_output.slang flags (one per optional buffer)
#define CYNKP_REMOD_DIFF_ALBEDO 1u
#define CYNKP_REMOD_SPEC_ALBEDO 2u
#define CYNKP_REMOD_EMISSIVE    4u
#define CYNKP_REMOD_WRITE_DIFF  8u
#define CYNKP_REMOD_WRITE_SPEC  16u

#endif // CYNKP_CONSTANTS_H
