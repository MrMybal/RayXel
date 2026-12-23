// SPDX-License-Identifier: MIT
//
// Every compute program cynpg_vk loads: the one list. src/vk/CMakeLists.txt reads it to compile the
// SPIR-V at build time, and cynpg::vk::spirvPrograms() (<cynpg/vk/shader_source.hpp>) exposes it at
// run time. docs/BuildManifest.md explains how a host compiles them itself.
//
// CYNPG_PROGRAM(name, source, entry point, profile, capabilities, defines)
//   name          SPIR-V file <name>.spv and the key of IShaderBinarySource::spirv(); prefixed with
//                 cynpg_ so that CyNPG's and CyNNL's programs can share one directory
//   source        file in shaders/kernels/
//   entry point   compute entry point (-entry, kept in the SPIR-V by -fvk-use-entrypoint-name)
//   profile       -profile
//   capabilities  -capability, space separated
//   defines       -D, space separated
// Every program: -target spirv -stage compute -fvk-use-entrypoint-name -emit-spirv-directly -O2
// -I shaders/public -I <CyNNL>/shaders/public. Keep one entry per line (CMake parses this file).

CYNPG_PROGRAM(cynpg_indirect_dispatch, "indirect_dispatch.slang", "BuildGuideDispatch", "spirv_1_6", "", "")
CYNPG_PROGRAM(cynpg_prepare_queries, "queries.slang", "PrepareGuideQueries", "spirv_1_6", "", "")
CYNPG_PROGRAM(cynpg_unpack_lobes, "queries.slang", "UnpackVmfLobes", "spirv_1_6", "", "")
CYNPG_PROGRAM(cynpg_weight_sums, "weights.slang", "SumTrainingWeights", "spirv_1_6", "", "")
CYNPG_PROGRAM(cynpg_weight_mean, "weights.slang", "UpdateWeightMean", "spirv_1_6", "", "")
CYNPG_PROGRAM(cynpg_kl_gradients, "kl.slang", "ComputeKlOutputGradients", "spirv_1_6", "", "")
