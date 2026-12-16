// Copyright (c) 2026 CyNCC Contributors
// SPDX-License-Identifier: MIT
//
// CYNCC_PROGRAM(name, source, entry point, profile, capabilities, defines)
// All programs compiled with: -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name.
// cyncc_inline_eval_coopvec is optional (disabled if VK_NV_cooperative_vector or SPIR-V absent).

CYNCC_PROGRAM(cyncc_indirect_dispatch, "indirect_dispatch.slang", "mainBuildIndirectDispatch", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_hash_accumulate, "hash_accumulate.slang", "mainAccumulatePhotons", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_resolve_positives, "resolve_targets.slang", "mainResolvePositives", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_resolve_negatives, "resolve_targets.slang", "mainResolveNegatives", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_balance_positives, "resolve_targets.slang", "mainBalancePositives", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_prepare_queries, "prepare_queries.slang", "mainPrepareQueries", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_composite_queries, "composite_queries.slang", "mainCompositeQueries", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_raster_query, "raster_caustics_query.slang", "mainRasterCausticsQuery", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_raster_scatter, "raster_caustics_scatter.slang", "mainScatterRasterGrid", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_raster_upsample, "raster_caustics_upsample.slang", "mainRasterCausticsUpsample", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_inline_eval, "inline_eval.slang", "mainInlineEval", "spirv_1_6", "", "")
CYNCC_PROGRAM(cyncc_inline_eval_bda, "inline_eval.slang", "mainInlineEval", "spirv_1_6", "", "CYNCC_INLINE_BDA=1")
CYNCC_PROGRAM(cyncc_inline_eval_coopvec, "inline_eval.slang", "mainInlineEval", "spirv_1_6", "spvCooperativeVectorNV", "CYNCC_COOPVEC=1 CYNCC_INLINE_BDA=1")
