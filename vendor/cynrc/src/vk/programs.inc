// Copyright (c) 2026 CyNRC Contributors
// SPDX-License-Identifier: MIT
//
// Every compute program cynrc_vk (VkNrcSession) loads: the one list. src/vk/CMakeLists.txt reads it
// to compile the SPIR-V at build time, and cynrc::vk::spirvPrograms() (shader_source.hpp) exposes it at
// run time. docs/BuildManifest.md explains how a host compiles them itself.
//
// CYNRC_PROGRAM(name, source, entry point, profile, capabilities, defines)
//   name          SPIR-V file <name>.spv and the key of IShaderBinarySource::spirv(). Every name starts
//                 with "cynrc_", so one engine-wide shader source can serve CyNNL's programs and these.
//   source        file in shaders/kernels/
//   entry point   compute entry point (-entry, kept in the SPIR-V by -fvk-use-entrypoint-name)
//   profile       -profile
//   capabilities  -capability, space separated
//   defines       -D, space separated
// Every program: -target spirv -stage compute -fvk-use-entrypoint-name -emit-spirv-directly -O2
// -I shaders/kernels -I shaders/public -I <CyNNL>/shaders/public. Keep one entry per line (CMake parses
// this file). cynrc_inline_eval_coopvec is optional: without it the CoopVec inline path is disabled.

CYNRC_PROGRAM(cynrc_indirect_dispatch, "indirect_dispatch.slang", "mainBuildIndirectDispatch", "spirv_1_5", "", "")
CYNRC_PROGRAM(cynrc_prepare_queries, "prepare_queries.slang", "mainPrepareQueries", "spirv_1_5", "", "")
CYNRC_PROGRAM(cynrc_composite_queries, "composite_queries.slang", "mainCompositeQueries", "spirv_1_5", "", "")
CYNRC_PROGRAM(cynrc_prepare_bootstrap, "prepare_bootstrap.slang", "mainPrepareBootstrap", "spirv_1_5", "", "")
CYNRC_PROGRAM(cynrc_resolve_training, "resolve_training.slang", "mainResolveTraining", "spirv_1_5", "", "")
CYNRC_PROGRAM(cynrc_blend_ema, "blend_ema.slang", "mainBlendEma", "spirv_1_5", "", "")
CYNRC_PROGRAM(cynrc_raster_gi_query, "raster_gi_query.slang", "mainRasterGiQuery", "spirv_1_5", "", "")
CYNRC_PROGRAM(cynrc_raster_gi_upsample, "raster_gi_upsample.slang", "mainRasterGiUpsample", "spirv_1_5", "", "")
CYNRC_PROGRAM(cynrc_inline_eval, "inline_eval.slang", "mainInlineEval", "spirv_1_5", "", "")
CYNRC_PROGRAM(cynrc_inline_eval_coopvec, "inline_eval.slang", "mainInlineEval", "spirv_1_6", "spvCooperativeVectorNV", "CYNRC_COOPVEC=1")
