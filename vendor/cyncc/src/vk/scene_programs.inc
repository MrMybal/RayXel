// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// Analytic 3D caustic scene GPU kernels (for tests, benchmarks, and visual validation).

CYNCC_PROGRAM(cyncc_scene_photon_trace, "scene_photon_trace.slang", "mainTracePhotons", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_scene_splat_grid, "scene_photon_trace.slang", "mainSplatPhotonsGrid", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_scene_gbuffer, "scene_gbuffer.slang", "mainRenderGbuffer", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_scene_emit_queries, "scene_emit_queries.slang", "mainEmitMode1Queries", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_scene_composite_grid, "scene_composite_grid.slang", "mainCompositeLightGrid", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_scene_pathtrace, "scene_pathtrace.slang", "mainPathTrace", "spirv_1_6", "", "")
