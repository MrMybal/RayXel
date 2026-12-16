// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Compute programs of the Cornell Box example renderer (cynrc_cornell_vk: tests, benchmarks and
// documentation images, not part of the runtime). Same format as programs.inc; always embedded.

CYNRC_PROGRAM(cynrc_cornell_pathtrace_ref, "cornell_pathtrace.slang", "mainCornellReference", "spirv_1_5", "", "")
CYNRC_PROGRAM(cynrc_cornell_pathtrace_nrc, "cornell_pathtrace.slang", "mainCornellPathTraceNrc", "spirv_1_5", "", "")
CYNRC_PROGRAM(cynrc_cornell_gbuffer, "cornell_gbuffer.slang", "mainCornellGBuffer", "spirv_1_5", "", "")
