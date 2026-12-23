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

## Unreleased

Corrections of the audit of 2026-12-22.

- **B1, large dispatches stay within the group count of the device.** With one query per pixel in 4K, `recordResolveQueries` asked for 129,600 groups in one direction, and Vulkan guarantees 65,535 only. The indirect dispatches of the queries and of the training records are now folded into two directions, as in CyNNL. `recordInlineEval` had the opposite defect: its dispatch was folded, but its shader ignored the second direction, so on such a device the samples past 4.2 million were never evaluated. Same results as before on devices without this limit. `cynrc_indirect_dispatch` takes 20 bytes of push constants instead of 16: a host that builds or ships CyNRC's SPIR-V itself must rebuild it.
- **B4, invalid space parameters are refused.** `setSpaceParams` took a NaN, empty or inverted scene box without an error, and the cache was silently wrong. It now applies the rules of `create()` and returns a `Status`; on an error the session keeps its parameters. The rules also refuse a box whose size overflows a float and an unknown mapping mode. `VkNrcSession::create` refuses a raster size of more than 2^32 - 1 pixels, which used to wrap to a small buffer, and CyNNL older than 0.4.0 no longer compiles. **API:** `CpuNrcSession::setSpaceParams` and `VkNrcSession::setSpaceParams` return `Status` instead of `void` and are no longer `noexcept`; calls that ignore the result still compile. Added: `validateSpaceParams()`.
- **O1, a session pays for the modes it uses only.** The buffers of raster GI (166 MB with the default 1920 × 1080) and of the queries (45 MB with the default 262,144) were allocated even when the host evaluates the cache in its own shaders. `VkNrcCreateInfo::modes` now takes the flags `kNrcModeQueries`, `kNrcModeInlineEval` and `kNrcModeRasterGi`. A mode left out allocates no buffer and builds no pipeline, among them the CoopVec inline kernel that takes minutes in some drivers; its capacities are not checked, and its `record*` function returns an error. A host that only trains and reads the cache in its own shaders passes 0. The default, `kNrcModeAll`, changes nothing. Added: `VkNrcSession::modes()`.
- **A1, the cache can be told that the light changed.** After a lamp was switched off, training alone left 89 % of its light in the cache 4 frames later and 42 % after 16 frames, because the averaged weights that queries read trail the trained ones by about 100 steps. `notifySceneChange(intensity, frames)`, on the CPU and Vulkan sessions, makes the next training calls (8 by default) run more optimizer steps and average the weights over the last few steps only: 14 % is left after 4 frames, 5 % after 16. The error of the rest of the scene doubles for a few frames (0.12 instead of 0.06), and is lower than without the call after 16 (0.070 against 0.079). Those training calls run 8 optimizer steps instead of 2 (Ultra, Balanced) or 1 (Lite), and cost as much more. Nothing changes for a host that does not call it. No box is asked for: drawing the training samples in the changed zone first was measured, and it gained little there while it degraded the rest; a host that can aim its training suffixes should send more of them where the light changed. **API:** added `notifySceneChange()`, `sceneReaction()`, `cynrc/core/scene_change.hpp`. **New program** `cynrc_blend_ema`: a host that ships CyNRC's SPIR-V itself must add it.
- **B2, raster GI at a reduced resolution no longer turns thin objects black.** Where the depth and normal weights rejected every low-resolution tap, `recordRasterGi` took the nearest one, even when it was sky: the indirect light of a thin object in front of the sky was 0. It now takes the valid tap of the 3 × 3 neighbourhood that looks most like the pixel (distance, depth and normal, with the weights of the filter), and 0 only when there is none. Depth differences were also divided by 0.1 unit at least, so surfaces closer than 0.1 unit were blended across their edges; they are now purely relative, and an image no longer depends on the unit of length. **Results** change for those pixels only: at half and quarter resolution, where every weight was null, or where the depth is under 0.1 unit. `cynrc_raster_gi_upsample` must be rebuilt by a host that ships CyNRC's SPIR-V itself; its interface is the same.
- **B3, training twice in one command buffer is ordered.** `recordTrain` and `recordResolveTrainingOnly` reset their internal counters without waiting for the earlier passes that use them, so a second call in the same command buffer could reset them while they were read. A barrier now comes first. No API or result change.

## Current limitations

- CyNNL 0.4.0 or later is required, as a sibling source checkout (default) or an installed package (`CYNRC_USE_INSTALLED_CYNNL=ON`). CyNRC itself does not yet provide an install/export package.
- Vulkan paths depend on the driver, device features enabled by the host and the selected CyNNL backend. Cooperative-vector support is optional; the CoopVec inline program is large and slow to build in the driver without a pipeline cache.
- Inline shaders read CyNNL’s live training buffers (CyNNL inline contract): no copy or synchronization beyond a barrier after training.
- The host owns rendering, resource lifetimes, queue submission and synchronization with its own passes and in-flight frames.
- Benchmark timings and image quality describe the bundled workload, not every scene or GPU.
- Download the complete repository and open `Documentation/Documentation.html` locally. GitHub’s source view does not run HTML documentation.

Use the [issue tracker](https://github.com/MrMybal/CyNRC/issues) for confirmed defects and reproducible reports.

[Français](VERSION.fr.md) · [README](README.md)
