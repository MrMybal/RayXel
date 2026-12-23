# CyNPG 0.2.0

Source distribution. No stable/alpha/beta designation has been established.

## Included

- C++20 CPU guiding with spherical vMF mixtures and defensive one-sample MIS.
- Weighted KL training through CyNNL 0.4 split training (external dL/dOutput), Adam and EMA.
- Non-owning Vulkan 1.3 direct/indirect recording on the host's shared `cynnl::vk::VkContext`.
- Record forms of every transfer (`recordInitialize`, `recordReset`, `recordUploadFromCpu`,
  `recordDownloadToCpu` + `applyDownloadToCpu`, `recordTrainStateReadback`): nothing submitted or
  waited on in a frame. Frozen weights (`setWeightsFrozen`) and reset to a seed's initial state.
- Inline guide queries with one interface for both paths: `cynpg` (FP16) and `cynpg_coopvec`
  (cooperative vectors when the network runs on CoopVec), through bound buffers
  (`InlineBindings`) or one device address (`InlineGuide`, `cynpgGuideInline`).
- Compute programs listed in `src/vk/programs.inc`; `CYNPG_EMBED_SPIRV=OFF` and
  `cynpg::vk::SpirvLibrary` for a host that compiles or ships the SPIR-V itself.
- Cyngine build conditions: `CYNPG_CYNGINE_STRICT`, `CYNPG_CYNGINE_TIER`,
  `scripts/validate_cyngine.py`, [build manifest](docs/BuildManifest.md).
- Lite, Balanced and Ultra presets, separate inference/training capacities.
- Indirect two-room scene, moving opening, PPM exports and GPU timestamps.
- Installable CMake package: `find_package(CyNPG 0.2)` -> `cynpg::core`, `cynpg::vk`, public Slang
  modules, compiled SPIR-V (`CYNPG_SPIRV_DIR`).
- English/French offline manual generated with CyDoc 0.2.0.

## Changes from 0.2.0

- **O1.** An indirect call (`recordQueryGuideIndirect`, `recordTrainStep` with a GPU count) dispatches
  its own passes with `vkCmdDispatchIndirect`, sized by the count instead of the capacity: 194 shader
  invocations instead of 131,137 for 17 queries in a 65,536 capacity. Same results. One more required
  program, `cynpg_indirect_dispatch`: a host that ships the SPIR-V itself must add it.
- **O2.** New `VkNpgCreateInfo::batchedQueries` (default `true`, unchanged). `false`, for a host that
  only evaluates the guide in its own shaders, keeps no scratch for batched queries: 35 MB of device
  memory instead of 194 MB for the default configuration. `recordQueryGuide*` is refused then;
  training and inline queries do not change.
- **A1. Training results change.** The training weights (luminance / pdf) are divided by their
  running mean before `maxTrainingWeight` caps them. In 0.2 a scene in physical units drove nearly
  every weight into the cap and the guide learned nothing; the same samples now give the same guide
  at any exposure. `maxTrainingWeight` becomes a contrast: 100 is a hundred times the mean
  observation. New `NpgConfig::normalizeTrainingWeight` (default `true`; `false` gives the weights of
  0.2) and `trainingWeightDecay` (0.9 per step), `TrainStats::weightScale`,
  `VkNpgSession::weightMeanBuffer()`, `importanceWeight()`, a `mean` parameter (default 1) on
  `trainingWeight()` / `cynpgTrainingWeight()`, and `cynpgImportanceWeight()` /
  `cynpgNormalizedWeight()` in Slang. `TrainStats::meanKl` and `meanWeight` use the new weights. Two
  more required programs, `cynpg_weight_sums` and `cynpg_weight_mean`.
- **A5. Requires CyNNL 0.4.2.** CyNPG imports CyNNL through the module CyNNL shares
  (`cynnl_import()`), so several libraries of the family fit in one build: a CyNNL that is already
  there is checked and reused, and the application's `CYNNL_*` cache options are no longer
  overwritten. The sources of CyNNL now build in `_cynnl/` instead of `cynnl/`.
  `cynpg::vk::SpirvLibrary` keeps its interface on top of CyNNL's class: `loadDirectory` now fails on
  a `.spv` file that exists but cannot be read (0.2 counted it as missing), and its copies no longer
  use the host allocator.
- **B1.** The door scene of the tests and the benchmark weights the light with the same clamped alpha
  as the sampling. Only its GPU renderer guiding every bounce with an alpha outside [0.25, 0.75] was
  biased; the benchmark already refused such a value and now says so before creating the device.

## Changes from 0.1.0

- Requires CyNNL 0.4 (`find_package(CyNNL 0.4)`, compile-time check of `CYNNL_VERSION`).
- `InlineBindings` gains the CoopVec buffers and `coopVecReady`; every slice is valid (placeholders
  for the buffers a network does not have). `cynpgQueryInlineFp16` is kept.
- `VkNpgCreateInfo` gains `deviceAddressBuffers` and `shaderSource`.
- Long-lived CPU memory goes through CyNNL's host allocator; nothing is kept at shutdown.
- The door scene's GPU programs are test/benchmark programs, read from a directory.
- Numerical results are unchanged: the same programs, the same initial network for a seed.

## Dependencies and limits

The neural dependency is CyNNL 0.4 (0.4.2 or later); its version is independent of CyNPG 0.2.0.
CoopVec inference accepts up to 64 outputs, so CyNPG's 32/48 padded outputs may run on CoopVec.
Inspect the active backend.

Inline FP16 has a high per-ray register/stack cost. Large integrated-GPU workloads may exceed
real-time budgets. A shader importing `cynpg_coopvec` carries about 7 MB of SPIR-V and takes
minutes to compile on a driver cache miss: keep a pipeline cache. Current presets guide radiance;
roughness is reserved metadata. Zero-count or non-finite training steps are skipped on the GPU.

Windows x64 (NVIDIA) and Linux x64 (WSL, Lavapipe) are the locally exercised platforms; ARM64
requires target validation. No binary release is included.

[Issue tracker](https://github.com/MrMybal/CyNPG/issues) ·
[Manual](Documentation/Documentation.html#/en/overview)
