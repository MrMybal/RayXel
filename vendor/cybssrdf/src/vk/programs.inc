// Copyright (c) 2026 CyBSSRDF Contributors
// SPDX-License-Identifier: MIT
//
// Every compute program cybssrdf_vk compiles and loads.
// CYBSSRDF_PROGRAM(name, source, entryPoint, profile, capabilities, defines)

CYBSSRDF_PROGRAM(random_walk_gen, "random_walk_gen.slang", "mainRandomWalkGen", "spirv_1_6", "", "")
CYBSSRDF_PROGRAM(bssrdf_loss_grad, "bssrdf_loss_grad.slang", "mainBssrdfLossGrad", "spirv_1_6", "", "")
CYBSSRDF_PROGRAM(eval_inline_bda_fp16, "bssrdf_eval_inline.slang", "mainEvalInline", "spirv_1_6", "", "CYBSSRDF_USE_BDA=1")
CYBSSRDF_PROGRAM(eval_inline_bda_coopvec, "bssrdf_eval_inline.slang", "mainEvalInline", "spirv_1_6", "spvCooperativeVectorNV", "CYBSSRDF_USE_BDA=1 CYBSSRDF_COOPVEC=1")
CYBSSRDF_PROGRAM(eval_inline_buf_fp16, "bssrdf_eval_inline.slang", "mainEvalInline", "spirv_1_6", "", "")
CYBSSRDF_PROGRAM(eval_inline_buf_coopvec, "bssrdf_eval_inline.slang", "mainEvalInline", "spirv_1_6", "spvCooperativeVectorNV", "CYBSSRDF_COOPVEC=1")
CYBSSRDF_PROGRAM(render_scene_rw, "bssrdf_render_scene.slang", "mainRenderRandomWalk", "spirv_1_6", "", "")
CYBSSRDF_PROGRAM(render_scene_fp16, "bssrdf_render_scene.slang", "mainRenderBssrdf", "spirv_1_6", "spvGroupNonUniformVote", "")
CYBSSRDF_PROGRAM(render_scene_coopvec, "bssrdf_render_scene.slang", "mainRenderBssrdf", "spirv_1_6", "spvCooperativeVectorNV spvGroupNonUniformVote", "CYBSSRDF_COOPVEC=1")
