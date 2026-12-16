# CyNCC — Cy Neural Caustics Cache

**CyNCC** is a standalone, engine-agnostic, real-time dynamic **Neural Caustics Cache** library built on **CyNNL 0.4.0** (`../CyNNL`) in **100% C++20 + Slang + Vulkan 1.3/1.4** (with a pure C++20 CPU backend for headless CI).

It solves the hardest remaining transport problem in real-time rendering — **caustic paths (`L S+ D E`)** through refractive glass, animated water surfaces (with optional 3-wavelength Cauchy chromatic dispersion), and curved specular metals — in **~0.6–1.8 ms/frame at 1080p/1440p** on an RTX 3090, with **zero baking**, **zero Python/PyTorch/CUDA**, and **strictly MIT** clean-room licensing.

---

## Philosophy & Architecture

Unidirectional Path Tracing (even with ReSTIR PT) struggles to discover `L S+ D E` caustic paths from the camera. **CyNCC** closes the gap with a fully dynamic per-frame online pipeline that works in **both Path Tracing and Raster engines**:

```mermaid
flowchart LR
    L["Light Photon Emission<br/>(32k–131k photons/frame)<br/>Snell + Fresnel + Cauchy RGB"] --> H["Dual-Scale Spatial Hash<br/>Accumulation<br/>Fine + 2x Coarse Density"]
    G["G-Buffer / Active Volume<br/>Negative Candidates<br/>+ Vacated-Cell History"] --> R["ResolveCausticTargets<br/>Area-Normalized E = sum(Phi)/A(n)<br/>+ Explicit Negatives (target=0)"]
    H --> R
    R --> T["CyNNL 0.4.0 Online Train<br/>MultiResHashGrid3D + SH2(n)<br/>Tiny MLP (Softplus, RelativeL2, Adam+EMA)"]
    T --> M1["Mode 1: Wavefront Indirect<br/>AABB-Culled Batched Query"]
    T --> M2["Mode 2: Inline Slang<br/>import cyncc; (BDA / CoopVec)"]
    T --> M3["Mode 3: Raster Caustics<br/>Full / Half / Quarter + Bilateral"]
```

### Key Techniques
1. **Snell–Descartes + Fresnel + Cauchy 3-Wavelength Chromatic Dispersion** (`include/cyncc/core/optics.hpp`):
   - Exact dielectrics (`scatterDielectric` with total internal reflection) and conductor Schlick Fresnel (`fresnelConductorSchlick`).
   - Cauchy dispersion `n(lambda) = A + B / lambda^2` evaluated at `650 nm / 532 nm / 450 nm` for physically grounded prismatic rainbow caustics.
2. **Dual-Scale Spatial Hash Density Estimation + Explicit Negative Sampling**:
   - Aggregates photon hits into a fine hash grid (`fineCellSize`) and a `2x` coarse fallback grid when a fine cell has fewer than `minFinePhotons` hits, using orientation-compensated surface cell area `A(n) = s^2 / (|nx| + |ny| + |nz|)` and an anti-firefly irradiance clamp.
   - Injects explicit zero-target negative samples from:
     1. Unlit G-Buffer / caustic-volume candidates (`0` photons in the cell),
     2. Tangent-plane boundary rings around bright caustic cells (sharpening caustic edges), and
     3. Temporally tracked **vacated cells** from the previous frame (eliminating ghost trails on moving water waves and moving glass objects).
   - Guarantees **far-field leakage < `1e-3`** (measured `3.6e-6` on CPU, zero parasitic glow outside caustic zones).
3. **Full CyNNL 0.4.0 Exploitation (Zero Duplication)**:
   - `MultiResHashGrid3D` (FP16 `half2` fused inference via `enableFusedInference = true`) + Tiny MLP (`LeakyReLU`, `Softplus(beta=1.0)` HDR output, `RelativeL2` loss, `Adam` + `EMA`).
   - Indirect GPU execution (`recordInferIndirect`, `recordTrainStepIndirect`) with split `maxInferBatchSize` / `maxTrainBatchSize`.
   - Public Slang modules (`shaders/public/cyncc.slang`, `shaders/public/cyncc_coopvec.slang`) wrapping `cynnlEvalInline` (FP16 & CoopVec, BDA & Bound Buffers) with automatic AABB culling and optional `/pi` Lambertian conversion.
   - Cyngine non-blocking conventions: `ExternalVkContext`, `IParallelExecutor`, `setHostAllocator`, `StagingRange`, `setWeightsFrozen`, `SpirvLibrary` (`CYNCC_EMBED_SPIRV=OFF`), and Slang flags `-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`.

---

## Scalable Presets

| Preset | Spatial Encoding | Normal Encoding | MLP Architecture | Target Hardware |
| :--- | :--- | :--- | :--- | :--- |
| **`Ultra`** | `HashGrid3D` (12L × 2F, base=16, `T=2^15`) | `SH2(n)` (9D) | `3 × 64` (Softplus) | High-end Desktop (RTX 3090/4090, RX 7900) |
| **`Balanced`** | `HashGrid3D` (10L × 2F, base=16, `T=2^14`) | `SH2(n)` (9D) | `2 × 32` (Softplus) | Mainstream Desktop / Consoles |
| **`Lite`** | `HashGrid3D` (8L × 2F, base=16, `T=2^13`) | `Id3(n)` (3D) | `2 × 16` (Softplus) | iGPU / Mobile / ARM64 |

---

## CMake Targets & Integration

| Target | Alias | Description |
| :--- | :--- | :--- |
| `cyncc_core` | `cyncc::core` | Pure C++20 (zero Vulkan). Links `cynnl::core`. Optics, density estimator + negative sampling, `CpuNccSession`, analytic test scene. |
| `cyncc_vk` | `cyncc::vk` | C++20 + Vulkan 1.3/1.4 + Slang SPIR-V 1.6. Links `cyncc::core` & `cynnl::vk`. `VkNccSession`, 13 runtime Slang compute shaders, public `cyncc.slang`. |
| `cyncc-tests-cpu` | — | Headless CPU test suite (optics, energy conservation, negative sampling `< 1e-3`, glass/cardioid convergence, dynamic motion, `IParallelExecutor`). |
| `cyncc-tests-vulkan` | — | Multi-vendor GPU test suite (CPU↔GPU parity across FP16/DP4a/CoopMat/CoopVec + Inline BDA, `SpirvLibrary`, `StagingRange`, visual PSNR/RelMSE vs 10M GT). |
| `cyncc-bench` | — | 1080p/1440p GPU timestamp breakdown benchmark & `.ppm` validation image dumper (`--dump-images <dir>`). |

### Build Examples

```bash
# 1. Headless CPU-only CI build (zero Vulkan SDK / zero GPU required)
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release --output-on-failure

# 2. Full Vulkan 1.3/1.4 + Slang build (pointing to sibling ../CyNNL)
cmake -S . -B build/vk-release -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCYNNL_DIR=../CyNNL -DCYNCC_ENABLE_VULKAN=ON \
      -DCYNNL_SLANGC_PATH=/path/to/slangc
cmake --build build/vk-release --parallel

# 3. External SPIR-V build (CYNCC_EMBED_SPIRV=OFF, load .spv via cyncc::vk::SpirvLibrary)
cmake -S . -B build/vk-noembed -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCYNCC_ENABLE_VULKAN=ON -DCYNCC_EMBED_SPIRV=OFF
```

Consuming in a host engine:
```cmake
add_subdirectory(external/CyNCC)
target_link_libraries(my_engine PRIVATE cyncc::vk) # or cyncc::core
```
Alternatively, configure with `-DCYNNL_DIR=../CyNNL` or install CyNNL 0.4.0 for `find_package(CyNNL 0.4 CONFIG)`.

---

## Quick API Overview

### Mode 1 — Wavefront Batched Indirect (`VkNccSession`)
```cpp
cyncc::NccConfig cfg = cyncc::makePresetConfig(cyncc::NccPreset::Balanced, spaceParams);
cyncc::vk::VkNccCreateInfo ci{};
ci.config = cfg;
ci.maxPhotons = 65536;
ci.maxQueries = 1920 * 1080;
ci.maxNegatives = 16384;
ci.deviceAddressBuffers = true;

auto sess = cyncc::vk::VkNccSession::create(vkCtx, ci).value();
sess.resetCache(queue, cmdPool); // or non-blocking sess.recordResetCache(cmd, stagingRange)

// Per frame inside your Vulkan command buffer:
sess.recordBeginFrame(cmd);
// ... your engine emits caustic photons into sess.photonBuffer() / photonCountBuffer()
// ... and optional G-buffer negative candidates into sess.negativeBuffer() / negativeCountBuffer()
sess.recordTrain(cmd);
sess.recordQueryIndirect(cmd, hdrColorBuf, /*additive=*/true, /*useEma=*/true);
```

### Mode 2 — Inline Slang (`import cyncc;`)
Add `shaders/public` (and CyNNL's `shaders/public`) to your Slang include paths:
```hlsl
import cyncc;

// Inside your Path Tracer hit shader (with L S+ D paths disabled to avoid double counting):
void shadeDiffuseHit(float3 worldPos, float3 worldNormal, float3 albedo,
                     uint64_t nccDeviceDataAddr, inout float3 radiance) {
    float3 causticRadiance = cynccEvalRadianceBda(nccDeviceDataAddr, worldPos, worldNormal);
    radiance += albedo * causticRadiance;
}
```
For Cooperative Vector inline evaluation on supported hardware, `import cyncc_coopvec;` and call `cynccEvalRadianceCoopVecBda(...)`.

### Mode 3 — Raster Caustics (G-Buffer Full / Half / Quarter + Edge-Aware Bilateral)
```cpp
cyncc::vk::RasterCausticsInputs ri{};
ri.width = 1920;
ri.height = 1080;
ri.resolution = cyncc::vk::RasterCausticsResolution::Quarter; // 2x2 grid + edge-aware bilateral upsample
ri.gbufferPosRough = gbufPosSlice;
ri.gbufferNormalValid = gbufNormalSlice;
ri.gbufferAlbedoDepth = gbufAlbedoSlice;
ri.additiveComposite = true;

sess.recordRasterCaustics(cmd, ri, hdrColorBuf, /*useEma=*/true);
```

---

## Validation Results

Autonomous 3D analytic test scene (**Dispersive Glass Sphere + Polished Gold Ring Cardioid + Animated Sinusoidal Water Waves**):

### 1. CPU Headless Tests (`cyncc-tests-cpu`)
- **9 / 9 test cases, 16,397 / 16,397 assertions passed** (`1.46 s`).
- Snell–Descartes refraction + Fresnel conservation (`R + T == 1.0`) + Cauchy RGB ordering (`n_B > n_G > n_R`).
- **Negative sampling far-field leakage**: mean irradiance outside caustic spot = **`3.63 × 10⁻⁶`** (target `< 1e-3`).
- Dynamic glass sphere motion adaptation: vacated site drops `6.50 → 0.15` while new site rises `1.37e-4 → 13.22`.

### 2. CPU ↔ GPU Parity (`cyncc-tests-vulkan`)
Measured max absolute difference against CPU FP32 reference across all modes and backends:

| Backend / Mode | RTX 3090 (subgroup=32) | AMD Radeon (subgroup=64) |
| :--- | :---: | :---: |
| Mode 1 Wavefront — `fp16` | `8.34e-6` | `5.29e-6` |
| Mode 1 Wavefront — `dp4a` | `8.19e-4` | `7.86e-4` |
| Mode 1 Wavefront — `coopmat` | `7.42e-5` | `1.88e-4` |
| Mode 1 Wavefront — `coopvec` | `8.33e-5` | N/A |
| Mode 2 Inline Slang (`FP16` Buffers & BDA) | `8.34e-6` | `5.29e-6` |
| Mode 2 Inline Slang (`CoopVec` BDA) | `8.33e-5` | N/A |

### 3. Visual Quality vs Ground Truth Light Tracing (10M Photons)
Evaluated on the full combined scene (`384×256` in `cyncc-tests-vulkan`, `960×640` in `cyncc-bench`):

| Method (64k photons/frame online) | RTX 3090 PSNR / RelMSE | AMD Radeon PSNR / RelMSE |
| :--- | :---: | :---: |
| Pure Path Tracing (`4 SPP`, no caustics) | `20.44 dB` / `0.0701` | `20.50 dB` / `0.0683` |
| Raw Photon Splatting (`64k` photons) | `26.64 dB` / `0.1216` | `26.18 dB` / `0.1292` |
| CyNCC Online — Frame 1 | `18.24 dB` / `0.1574` | `18.32 dB` / `0.1578` |
| CyNCC Online — Frame 5 | `28.64 dB` / `0.0177` | `28.79 dB` / `0.0172` |
| CyNCC Online — Frame 15 | `34.38 dB` / `0.0056` | `34.04 dB` / `0.0061` |
| **CyNCC Online — Frame 30 (Mode 1)** | **`35.86 dB` / `0.0038`** (`36.45 dB` @ 960×640) | **`35.28 dB` / `0.0043`** |
| **Mode 3 Raster Caustics — Full** | **`35.86 dB` / `0.0038`** | **`35.28 dB` / `0.0043`** |
| **Mode 3 Raster Caustics — Quarter + Bilateral** | **`32.64 dB` / `0.0094`** | **`32.42 dB` / `0.0099`** |
| **Dynamic Animated Water Waves (Frame 45)** | **`32.18 dB` / `0.0058`** | **`32.19 dB` / `0.0058`** |

---

## Performance Benchmarks (`cyncc-bench`)

Full online pipeline breakdown (**65,536 photons/frame**, `TracePhotons` + `Accumulate & Resolve` + `CyNNL Online Train` + `Mode 3 Query`):

### NVIDIA GeForce RTX 3090 (`subgroup=32`, `CoopVec` Infer / `CoopMat` Train)

| Resolution | Configuration | Trace (ms) | Resolve (ms) | Train (ms) | Query (ms) | **Total (ms)** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1920×1080** | `Ultra / Full` | 0.027 | 0.062 | 1.198 | 1.797 | **3.084** |
| **1920×1080** | `Ultra / Quarter+Bilat` | 0.027 | 0.063 | 1.072 | 0.309 | **1.470** |
| **1920×1080** | `Balanced / Full` | 0.027 | 0.064 | 0.752 | 1.009 | **1.852** |
| **1920×1080** | `Balanced / Quarter+Bilat` | 0.027 | 0.064 | 0.699 | 0.243 | **1.033** |
| **1920×1080** | `Lite / Full` | 0.027 | 0.074 | 0.317 | 0.774 | **1.192** |
| **1920×1080** | `Lite / Quarter+Bilat` | 0.027 | 0.074 | 0.293 | 0.222 | **0.616** |
| **2560×1440** | `Ultra / Full` | 0.027 | 0.102 | 1.135 | 3.252 | **4.515** |
| **2560×1440** | `Ultra / Quarter+Bilat` | 0.027 | 0.063 | 1.095 | 0.560 | **1.745** |
| **2560×1440** | `Balanced / Full` | 0.027 | 0.064 | 0.748 | 1.744 | **2.583** |
| **2560×1440** | `Balanced / Quarter+Bilat` | 0.027 | 0.064 | 0.720 | 0.402 | **1.213** |
| **2560×1440** | `Lite / Full` | 0.027 | 0.074 | 0.294 | 1.371 | **1.765** |
| **2560×1440** | `Lite / Quarter+Bilat` | 0.027 | 0.074 | 0.295 | 0.396 | **0.792** |

**1080p Inference Backend Scaling (RTX 3090, `Balanced`):**
- Full Query: `fp16` `2.174 ms` → `dp4a` `1.715 ms` → `coopmat` `1.381 ms` → **`coopvec` `1.074 ms`** (2.02× over FP16).
- Quarter+Bilateral Query: `fp16` `0.327 ms` → `dp4a` `0.308 ms` → `coopmat` `0.243 ms` → **`coopvec` `0.241 ms`**.

### AMD Radeon(TM) Graphics (Integrated RDNA2, `subgroup=64`, `CoopMat 16×16×16`)

| Resolution | Configuration | Trace (ms) | Resolve (ms) | Train (ms) | Query (ms) | **Total (ms)** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1920×1080** | `Ultra / Quarter+Bilat` | 0.848 | 1.412 | 34.341 | 15.095 | **51.695** |
| **1920×1080** | `Balanced / Quarter+Bilat` | 0.848 | 1.265 | 21.329 | 8.553 | **31.995** |
| **1920×1080** | `Lite / Quarter+Bilat` | 0.848 | 1.177 | 8.040 | 6.998 | **17.063** |
| **2560×1440** | `Balanced / Quarter+Bilat` | 0.847 | 1.282 | 21.885 | 14.837 | **38.852** |
| **2560×1440** | `Lite / Quarter+Bilat` | 0.848 | 1.280 | 8.122 | 12.114 | **22.364** |

**1080p Inference Backend Scaling (AMD Radeon, `Balanced` Full Query):**
`fp16` `243.103 ms` → `dp4a` `97.029 ms` (2.5×) → **`coopmat` `60.810 ms`** (4.0× over FP16).

---

## Validation Image Dumps (`--dump-images`)

Run `cyncc-bench --dump-images out/ppm` (or `--dump-only --dump-images out/ppm`) to generate all validation renders (`960×640`, ACES filmic tone-mapped `.ppm`):

- `gt_caustics_10M.ppm` — Ground-truth 10M-photon light-tracing reference
- `pt_4spp_no_caustics.ppm` — Pure 4 SPP unidirectional path tracing (`20.43 dB`)
- `raw_photons_64k.ppm` — Raw 64k-photon single-frame splatting (`26.59 dB`)
- `cyncc_combined_30f.ppm` — CyNCC online 30 frames, 64k photons/frame (`36.45 dB`, `RelMSE = 0.0029`)
- `cyncc_glass_dispersion.ppm` — Dispersive glass sphere with 3-wavelength Cauchy RGB chromatic fringes
- `cyncc_cardioid_ring.ppm` — Polished gold ring reflective cardioid caustic
- `cyncc_water_wave_t1.ppm` / `cyncc_water_wave_t2.ppm` — Animated sinusoidal water waves (`t = 0.00s` vs `t = 1.50s`)

---

## License

Strictly **MIT License** — see [LICENSE](LICENSE). Zero GPL/LGPL or proprietary dependencies.
