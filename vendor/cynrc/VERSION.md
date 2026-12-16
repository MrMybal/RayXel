# CyNRC 0.2.0

Source distribution. This version identifies the C++ library in `CMakeLists.txt`; the documentation reader is a separate component, **CyDoc 0.2.0**. No prebuilt SDK or standalone application release is supplied with this snapshot.

## Included

- CPU cache sessions and matching C++/Slang data layouts and math helpers.
- Vulkan wavefront query resolution, inline FP16/cooperative-vector queries and raster GI with bilateral reconstruction.
- Online suffix training, bootstrap, reflectance factorization, Adam and EMA through CyNNL.
- Ultra, Balanced and Lite configurations, a Cornell Box example and GPU benchmarks.
- Complete English/French READMEs and an offline bilingual manual.

## New in 0.2.0 (CyNNL 0.4)

- **CyNNL 0.4.0** is required (CPU parameters are `cynnl::Vector<T>`; see CyNNL's `docs/migration-0.4.md`).
- **SPIR-V from a folder or from the host**: `CYNRC_EMBED_SPIRV=OFF`, `cynrc::vk::SpirvLibrary`, `VkNrcCreateInfo::shaderSource` or `ExternalVkContext::shaderSource`. Every program is named `cynrc_…`; the list is in `src/vk/programs.inc` and [docs/BuildManifest.md](docs/BuildManifest.md).
- **Recording forms** for every transfer: `recordUploadFromCpu`, `recordDownloadToCpu` + `applyDownloadToCpu`, `recordResetCache`, `recordTrainStateReadback`. Nothing in the per-frame path submits or waits.
- **One inline call** for both paths: `cynrcEvalInline(…, space, desc, network)` in `cynrc` and `cynrc_coopvec`, on bound buffers (`CynnlInlineBuffers`) or device addresses (`CynnlInlineAddresses`).
- **Device addresses**: `VkNrcCreateInfo::deviceAddressBuffers` and the `NrcDeviceData` block (`deviceDataAddress()`), with `cynrcLoadDeviceData` and the `…At` append helpers, for host shaders whose bindings are counted.
- **Determinism**: `setWeightsFrozen` and `recordResetCache(cmd, staging, seed)`; `deterministicTraining` for ordered reductions.
- **Memory and backends**: the session's CPU memory goes through `cynnl::setHostAllocator`; `allocatedDeviceMemoryBytes()`, `activeInferBackend()`, `activeTrainBackend()`.
- **Units** are documented: one frame and one unit for positions and the scene box (Cyveyl: camera-relative centimetres, the box given in that frame each frame).
- The inline kernel has 11 bindings (one source, `cynrc_inline_eval` and `cynrc_inline_eval_coopvec`); the Cornell Box renderer moved to its own targets (`cynrc_cornell`, `cynrc_cornell_vk`).
- doctest is in `third_party/`: configuring downloads nothing.

## Current limitations

- CyNNL 0.4.0 or later is required, as a sibling source checkout (default) or an installed package (`CYNRC_USE_INSTALLED_CYNNL=ON`). CyNRC itself does not yet provide an install/export package.
- Vulkan paths depend on the driver, device features enabled by the host and the selected CyNNL backend. Cooperative-vector support is optional; the CoopVec inline program is large and slow to build in the driver without a pipeline cache.
- Inline shaders read CyNNL’s live training buffers (CyNNL inline contract): no copy or synchronization beyond a barrier after training.
- The host owns rendering, resource lifetimes, queue submission and synchronization with its own passes and in-flight frames.
- Benchmark timings and image quality describe the bundled workload, not every scene or GPU.
- Download the complete repository and open `Documentation/Documentation.html` locally. GitHub’s source view does not run HTML documentation.

Use the [issue tracker](https://github.com/MrMybal/CyNRC/issues) for confirmed defects and reproducible reports.

[Français](VERSION.fr.md) · [README](README.md)
