# CyNM 0.3.1

Source distribution. Build the library and command-line tools from the repository. No stable/alpha/beta designation or prebuilt application release has been established.

## Included

- CPU evaluation and distillation; optional Vulkan inference and FP16 training through CyNNL 0.4.2.
- NeuralParametric and reciprocal NeuralBrdf modes, three profiles, four original procedural references and analytic GGX fallback.
- `.cynm` v1 serialization, exact cosine/GGX mixture sampling, inline Slang and batched direct/indirect recording.
- Comparative sphere rendering, timestamp benchmarks and an English/French manual generated with **CyDoc 0.2.0**.

## Changes in 0.3.1

Corrections of the audit of 2026-12-22. The API only grows and existing `.cynm` files load as before. Car paint, velvet and woven cloth now bake to larger files by default (B1).

- **B1, flakes and threads are learned.** The grid had 8 to 64 cells per tile, too few for the flakes of car paint and the threads of woven cloth (48 and 64 per tile): the network learned their average, and PSNR hid it (woven cloth: 32 dB with every thread lost).
  - **The grid is adjustable**: `BakeOptions::gridResolution` (`cynm-bake --grid N`), the cells per tile of its finest level, a multiple of 8 from 16 to 1024. By default each material asks for its own with `MaterialSource::gridResolution()`: 64 as before (`standardGridResolution`) for brushed metal and for a host's material that says nothing, 256 (`fineGridResolution`) for car paint, woven cloth and velvet. Count four cells for each repeat of a pattern; two are not enough.
  - **Steps follow the grid**: `BakeOptions::steps` is now 0 by default, 500 steps for a grid of 64 as before and 8 000 for 256, the same number of samples per cell. With 500 steps a fine grid stays empty. A step count given explicitly is kept: raise it for these materials.
  - **Lost detail is measured**: `QualityReport::detail` is the part of the reference's variation over uv the network reproduces (1 = all, 0 = none; a constant offset does not count), with `detailSamples` (0 = not measured). `cynm-bake` prints it and warns below 0.5. Both are saved in the `.cynm` file at offsets 180 and 184, padding until now: the format stays at version 1 and older files read as not measured.
  - **Result**, default options, Tiny, `NeuralBrdf` / `NeuralParametric`: detail 0.89 / 0.87 for car paint, 0.93 / 0.88 for woven cloth, 0.91 / 0.94 for velvet, against about 0 for all of them. **Bake these materials again to get their pattern.**
  - **Cost** of the fine grid: a file of 1.4 MB instead of 0.1 MB, and 2 MB of GPU memory per material instead of 0.13 MB (CyNNL keeps the FP32 and FP16 values, trained and averaged; an evaluation reads 340 KiB of them instead of 21). A bake takes 6 to 13 s on the CPU instead of about 1 s. On an RTX 3090 the evaluation time is the same in screen order, and 1 to 1.1 times longer with random uv (1.4 at worst).
- **A1, bake your own materials** (new): `distill`, `measureQuality` and `fitSamplingGuide` take a `MaterialSource`, an interface with one function to write, `evaluate(SurfaceSample)`: the BRDF. `evaluateParameters` (optional) opens `NeuralParametric`, `envelope` (optional) imposes the envelope of `NeuralBrdf`. Without them the baker fits the envelope (`fitEnvelope`) and the analytic fallback on the BRDF. `ReferenceMaterial` is now one of these sources: code that calls `distill(ReferenceMaterial(...), ...)` compiles unchanged. A material that returns a value that is not finite is refused. Bakes of the references in `NeuralBrdf` differ in the last bits (the target is the BRDF divided by its envelope, for every material); the quality is the same.
- **B2, no more seam between tiles**: uv wraps but the grid did not repeat, so the two sides of a tile had no reason to match: brushed metal jumped by up to 0.2 (on a scale of 0 to 1) at every repetition. The grid is now periodic, on the CPU and on every GPU path. **CyNNL 0.4.2 is required** (`EncodingConfig::periodic`). New bakes have the same size and quality, with other values. Existing `.cynm` files load and look as before, seam included: **bake them again to remove it**. A new file is refused by a CyNM built on CyNNL 0.4.1 or older. In a host shader, use CyNNL 0.4.2's Slang modules as well.
- **B3, the documentation states the right version**: the README, the design notes and the manual announced 0.1.0, 0.2 or 0.3.0. The test `cynm-doc-versions` now compares them with `CMakeLists.txt`.

## Changes in 0.3.0

- CyNNL 0.4 (`4b3812b`): `find_package(CyNNL 0.4)`; the CyNM package is `find_package(CyNM 0.3)`.
- No synchronous upload: `VkNeuralMaterial::create(ctx, asset, VkNeuralMaterialDesc)` records and submits nothing, and `recordUpload(cmd, asset, staging)` records the weights into the host's command buffer from a `StagingRange` the host owns (`uploadStagingBytes()`). `createAndUpload` keeps the one-submission form for tools and tests. **API change**: the old `create(ctx, asset, queue, pool, ...)` is gone; `GpuTraining(ctx, queue)` no longer takes a command pool and moves weights with CyNNL's `record…` transfers.
- Inline evaluation through device addresses, for Cyveyl's `pathHookResolveMaterial`: `VkNeuralMaterialDesc::deviceAddresses`, `inlineAddresses()`, and `inlineMaterial()`, a 256-byte record (`CynmInlineMaterial` in Slang) with everything one material needs.
- One inline interface for both paths: `cynmEvalInline`, `cynmEvalMaterialInline` and `cynmParametersInline` have the same signature in `cynm` (FP16) and `cynm_coopvec` (CoopVec, falling back to FP16), with `CynnlInlineAddresses` or `CynnlInlineBuffers`. `cynmEvalInlineCoopVec<HidN>` reads through generic storage. The tangent-frame convention is documented, with `cynmToTangent` / `cynmFromTangent`. The CoopVec module instantiates one shape per profile width (16, 32, 64); `-DCYNM_COOPVEC_HIDDEN_WIDTH=<w>` keeps only one, since creating a CoopVec pipeline is slow on NVIDIA drivers.
- SPIR-V from files or from the host: CyNM's programs are listed in `src/vk/programs.inc` and `cynm::spirvPrograms()`; `CYNM_EMBED_SPIRV=OFF` builds `cynm_vk` without them, and `cynm::SpirvLibrary` gives them through `ExternalVkContext::shaderSource` next to CyNNL's. `docs/BuildManifest.md` lists programs, definitions, dependencies and the engine conditions.
- Cyngine build: `CYNM_CYNGINE_STRICT`, `CYNM_CYNGINE_TIER` and `scripts/validate_cyngine.py` (engine toolchain, four tiers, `--wsl`). The tests check a host executor (no CyNNL thread), that no CyNNL host memory and no Vulkan host allocation is left at exit, and run a second time with the common path forced and every program read from files. The tools ask for Vulkan 1.4 when the loader offers it.
- Known issue: on Mesa llvmpipe, inline evaluation through device addresses faults with CyNM's networks (CyNNL 0.4.0's FP16 path; correct on NVIDIA, bound buffers fine on llvmpipe). The Vulkan test skips that variant on a software device (`CYNM_VK_INLINE_ADDRESSES_ON_CPU=1` runs it).

## Changes in 0.2.0

- CyNNL 0.3: the device is created from `queryDeviceRequirements`, CyNM kernels use `ComputeKernel` and `cynnl_add_slang_shader`, inline Slang follows `InlineEvalDescBuffer` and `inlineInferBindings`, and indirect counts accept any 4-byte offset.
- `VkNeuralMaterial` runs CyNNL's batch kernels then one decode pass on every backend (as fast as 0.1.0 or faster on every profile, up to 3.7×); `beginFrame` and `maxFramesInFlight` cover hosts without push descriptors.
- GPU baking records several steps per submission and reads losses back without blocking; `skippedSteps()` reports steps the optimizer skipped.
- `cynmEvalInlineCoopVec<HidN>` evaluates one cooperative-vector width in host shaders. CMake 3.23 is required; `CYNM_FIND_CYNNL` consumes an installed CyNNL, and `CYNM_INSTALL` then provides `find_package(CyNM)`.
- Fixes: the PBR diffuse weight is clamped at zero (the BRDF could turn negative with metallic, clearcoat and sheen at 1); Mode 2 PSNR measures the modulation with a unit peak and no longer depends on the validation sample count; `save` writes a temporary file and renames it; `CpuNeuralMaterial` rejects temporary assets; `--seed` accepts 64-bit values.
- Training and validation redraw guide samples that fall below the surface. Static libraries, private Windows macros, a table-driven CRC32, C++/Slang parity tests of the analytic helpers, AddressSanitizer/UBSan and libFuzzer builds, and CI actions pinned by SHA.

## Representation and platform limits

Mode 2 modulates a fixed analytic envelope and cannot represent arbitrary BRDFs outside it. Its path estimator is unbiased for its represented BRDF; approximation error against a source remains. Mode 1's view-dependent parameters do not promise reciprocity. Tangent normals are supplied for host integration; the built-in PBR evaluator uses the macro normal.

The references have distinct parametric and reciprocal BRDF contracts. Their compact graphs do not demonstrate a neural runtime advantage. The example path renderer traces a convex sphere to a procedural HDR environment, rather than a general multi-object scene. There is no general external material-graph importer or HDR-file loader.

Medium keeps 3×64 so existing assets stay valid. GPU training uses FP16. CPU inference is reentrant (since CyNNL 0.3) and allocates its scratch per call. Vulkan resources and their context must outlive submitted work.

Local development covered Windows x64 and an RTX 3090. Linux, ARM64, AMD and Lavapipe need target validation; the CI configuration is not a compatibility guarantee. Files are intended for trusted asset pipelines; CRC32 is corruption detection, not authentication.

## Issues and dependencies

Report reproducible problems through the [issue tracker](https://github.com/MrMybal/CyNM/issues). No bug-by-bug release list is published. Consult the manual for troubleshooting and the README for dependency/license scope. CyDoc's version is independent of the CyNM library version.
