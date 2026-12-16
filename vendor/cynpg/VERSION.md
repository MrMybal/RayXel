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

## Changes from 0.1.0

- Requires CyNNL 0.4 (`find_package(CyNNL 0.4)`, compile-time check of `CYNNL_VERSION`).
- `InlineBindings` gains the CoopVec buffers and `coopVecReady`; every slice is valid (placeholders
  for the buffers a network does not have). `cynpgQueryInlineFp16` is kept.
- `VkNpgCreateInfo` gains `deviceAddressBuffers` and `shaderSource`.
- Long-lived CPU memory goes through CyNNL's host allocator; nothing is kept at shutdown.
- The door scene's GPU programs are test/benchmark programs, read from a directory.
- Numerical results are unchanged: the same programs, the same initial network for a seed.

## Dependencies and limits

The neural dependency is CyNNL 0.4; its version is independent of CyNPG 0.2.0.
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
