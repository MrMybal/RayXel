# CyBSSRDF — Neural Shape-Adaptive Subsurface Scattering

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**CyBSSRDF** is a standalone, engine-agnostic, real-time **Neural BSSRDF** library built on [**CyNNL 0.4.0**](../CyNNL) in **100% C++20 + Slang + Vulkan 1.3/1.4** (zero Python, zero PyTorch, zero CUDA), with an integrated exact CPU & GPU volumetric Random-Walk baker and headless CPU CI.

Inspired by Vicini et al. (SIGGRAPH 2019, *A Learned Shape-Adaptive Subsurface Scattering Model*) adapted for modern real-time GPU rendering, CyBSSRDF replaces 10–20 expensive internal Random-Walk bounces with **1 tiny MLP evaluation (`cynnlEvalInline`) + 1 geometric probe**, preserving local curvature, local thin-geometry backlit translucency (ears, noses, fingers, candles, leaves), and strict energy conservation.

---

## Highlights

- **Strict MIT Clean-Room License**: Zero proprietary or GPL/LGPL dependencies.
- **Zero-Duplication CyNNL 0.4.0 Integration**: Consumes `cynnl::core` and `cynnl::vk` via `add_subdirectory(${CYNNL_DIR} ...)` or `find_package(CyNNL 0.4 CONFIG)`.
  - Uses CyNNL 0.4.0 **Split Forward / Backward** (`recordTrainForward` / `recordTrainBackward`, `trainStepFromOutputGrad`) with custom exact host/GPU gradients: spatial mixture **NLL** + **RelativeL2** (chromatic front reflectance, backlit transmittance, near/far spectral split) + **energy conservation penalty**.
  - Uses **`cynnlEvalInline`** (`CynnlInlineAddresses` BDA & `CynnlInlineBuffers`, FP16 and `VK_NV_cooperative_vector` CoopVec) for direct inline evaluation inside Path Tracing or Raster shaders.
  - Full Cyngine non-blocking conventions: `ExternalVkContext`, `IParallelExecutor`, `setHostAllocator` (`cynnl::Vector<T>`), `StagingRange`, `SpirvLibrary` (`CYBSSRDF_EMBED_SPIRV=OFF` supported), Slang flags `-profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name`.
- **Two Real-Time Modes + Analytical Fallback**:
  - **Mode 1 (`PathTraceSurrogate`)**: 2-lobe anisotropic shifted tangent mixture $(\pi_k, \sigma_{k,x}, \sigma_{k,y}, \delta_k)$, exact MIS-compatible PDF ($\iint p = 1.0$), chromatic transmittance $T_{\mathrm{rgb}}(\mathbf{x}_o, \mathbf{x}_i)$, and backlit transmission.
  - **Mode 2 (`RealTimeEval`)**: Single-pass inline backlit translucency + curvature/thickness-adaptive multi-radius chromatic filter weights for Raster / low-budget Path Tracing.
  - **Fallback (`Backend::AnalyticalBurley`)**: Exact Christensen-Burley Normalized Diffusion for ARM64-Low fallback and baseline comparison.
- **Strict Structural Energy Conservation**: $R_c = \sigma(z_R) \in (0, 1)$, $T_{\mathrm{back},c} = (1 - R_c)\,\sigma(z_T) \in (0, 1 - R_c) \implies R_c + T_{\mathrm{back},c} < 1.0$ by construction (verified by white-furnace tests).
- **Exact Volumetric Random-Walk Baker (CPU & GPU Slang)**: Hero-wavelength spectral MIS tracking, Henyey-Greenstein phase function, exact dielectric Fresnel refraction & Total Internal Reflection across 5 analytical calibration geometries (semi-infinite slab, thin slab, sphere, thin wedge/ear, cylinder) and 5 built-in material presets (`HumanSkin`, `CandleWax`, `WhiteMarble`, `Jade`, `PlantLeaf` + `Universal`).
- **Versioned `.cybssrdf` Binary Format**: IEEE 802.3 CRC32 header + payload verification, zero Vulkan dependency in `cybssrdf::core`.

---

## CMake Targets & Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full technical specification (16-float local geometric descriptor, 16-float output decoding, loss derivatives, and `.cybssrdf` wire format).

| Target | Alias | Dependencies | Purpose |
|--------|-------|--------------|---------|
| `cybssrdf_core` | `cybssrdf::core` | `cynnl::core` (0 Vulkan) | `.cybssrdf` + CRC32, CPU Random-Walk, Burley fallback, lobes/PDF/sampling, exact loss+grad & finite-diff check, `CpuBssrdfSession`, backlit scene |
| `cybssrdf_vk` | `cybssrdf::vk` | `cybssrdf::core`, `cynnl::vk` | `VkBssrdfSession`, GPU Random-Walk, GPU loss/grad, `SpirvLibrary`, public `shaders/public/cybssrdf.slang` & `cybssrdf_coopvec.slang` |
| `cybssrdf_bake` | `cybssrdf::bake` | `cybssrdf::core` (+ `cybssrdf::vk`) | CPU & GPU Random-Walk bakers using CyNNL 0.4.0 split forward/backward |
| `cybssrdf-bake` | — | `cybssrdf::bake` | Standalone baking CLI (`--backend auto\|gpu\|cpu`, `--preset tiny\|balanced\|ultra`, `--material skin\|wax\|marble\|jade\|leaf\|universal`) |
| `cybssrdf-tests-cpu` | — | `cybssrdf::core`, `cybssrdf::bake` | Headless CI test suite (CRC32, PDF integral, finite-diff grads, white furnace, Cyngine hooks, CPU convergence) |
| `cybssrdf-tests-vulkan` | — | `cybssrdf::vk`, `cybssrdf::bake` | Cross-vendor Vulkan test suite (FP16/DP4a/CoopMat/CoopVec + inline BDA/Buffers parity, GPU RW & loss parity, backlit scene accuracy & speedup) |
| `cybssrdf-bench` | — | `cybssrdf::core`, `cybssrdf::vk` | 1080p/1440p GPU benchmarks + `.ppm` image dumps |

---

## Building & Testing

### Headless CPU-Only (CI Mode, Zero Vulkan)
```bash
cmake -S . -B build/cpu-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCYBSSRDF_ENABLE_VULKAN=OFF \
  -DCYBSSRDF_WARNINGS_AS_ERRORS=ON \
  -DCYNNL_DIR=../CyNNL
cmake --build build/cpu-release --parallel
ctest --test-dir build/cpu-release --output-on-failure
```

### Vulkan 1.3/1.4 + Slang (Desktop GPUs)
```bash
cmake -S . -B build/vk-release -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCYBSSRDF_ENABLE_VULKAN=ON \
  -DCYBSSRDF_WARNINGS_AS_ERRORS=ON \
  -DCYNNL_DIR=../CyNNL
cmake --build build/vk-release --parallel
ctest --test-dir build/vk-release --output-on-failure

# Run Vulkan tests on a specific GPU (e.g., AMD Radeon):
CYNNL_VK_DEVICE=AMD ./build/vk-release/cybssrdf-tests-vulkan
```

### External SPIR-V Mode (`CYBSSRDF_EMBED_SPIRV=OFF`)
```bash
cmake -S . -B build/vk-noembed -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCYBSSRDF_ENABLE_VULKAN=ON \
  -DCYBSSRDF_EMBED_SPIRV=OFF \
  -DCYNNL_DIR=../CyNNL
cmake --build build/vk-noembed --parallel
./build/vk-noembed/cybssrdf-tests-vulkan
```

### Baking a Model via `cybssrdf-bake`
```bash
./build/vk-release/cybssrdf-bake \
  --backend gpu \
  --preset balanced \
  --material skin \
  --steps 400 --batch 4096 --walks 32 \
  --output skin_balanced.cybssrdf
```

### Running Benchmarks & Dumping `.ppm` Images
```bash
./build/vk-release/cybssrdf-bench --dump-images results --spp 4
```
Produces 5 ACES-tonemapped `.ppm` comparisons in `results/`:
- `gt_random_walk.ppm` — 16-bounce volumetric Random-Walk (512 SPP) Ground Truth
- `burley_dipole.ppm` — Christensen-Burley analytical dipole baseline
- `cybssrdf_pt.ppm` — CyBSSRDF Mode 1 (`PathTraceSurrogate`, 1 probe)
- `cybssrdf_backlit_ear.ppm` — Closeup of the strongly backlit thin ear wedge
- `error_vs_gt.ppm` — False-color relative error heatmap vs Ground Truth

---

## Benchmarks & Validation Results

Measured on real hardware (`Vulkan 1.4`, `DEVICE_LOCAL` buffers, `4 SPP` backlit closeup SSS workload, 600-step Universal models baked on GPU):

### 1. Visual Accuracy vs 16-Bounce Random-Walk (512 SPP) Ground Truth (`640×360`)

| Method | Full Scene PSNR | Full Scene RelMSE | Thin Backlit Zone PSNR | Thin Backlit Zone RelMSE |
|--------|----------------:|------------------:|-----------------------:|-------------------------:|
| Analytical Christensen-Burley (dipole) | 13.13 dB | 1.6251 | 12.28 dB | 0.5237 |
| **CyBSSRDF Tiny (2×16) — Mode 1** | **18.66 dB (+5.53 dB)** | **0.2157 (7.5× lower)** | **18.76 dB (+6.48 dB)** | **0.2702 (1.94× lower)** |
| **CyBSSRDF Balanced (2×32) — Mode 1** | **18.99 dB (+5.86 dB)** | **0.1951 (8.3× lower)** | **18.81 dB (+6.53 dB)** | **0.2979** |
| **CyBSSRDF Balanced (2×32) — Mode 2** | **18.91 dB (+5.78 dB)** | **0.1993 (8.2× lower)** | **18.61 dB (+6.33 dB)** | **0.3128** |
| **CyBSSRDF Ultra (3×48) — Mode 1** | **19.18 dB (+6.05 dB)** | **0.1874 (8.7× lower)** | **18.70 dB (+6.42 dB)** | **0.3109** |

### 2. GPU Frame Time — NVIDIA GeForce RTX 3090 (CoopVec + CoopMat + DP4a + BDA)

Baker throughput: **73.6 – 93.7 M Random-Walks/s** (~0.85–1.07s for 78.6M walks / 600 steps).

| Method / Preset × Backend | 1080p (`1920×1080`) | Speedup vs RW | 1440p (`2560×1440`) | Speedup vs RW |
|---------------------------|--------------------:|--------------:|--------------------:|--------------:|
| Random-Walk 16-bounce (GT) | 3.520 ms | 1.00× | 5.324 ms | 1.00× |
| Analytical Burley (dipole) | 0.256 ms | 13.74× | 0.254 ms | 20.94× |
| **CyBSSRDF Tiny × CoopVec (Inline M2)** | **0.331 ms** | **10.63×** | **0.780 ms** | **6.83×** |
| **CyBSSRDF Tiny × CoopVec (Inline M1)** | **0.406 ms** | **8.66×** | **0.902 ms** | **5.90×** |
| **CyBSSRDF Balanced × CoopVec (Inline M2)** | **0.517 ms** | **6.81×** | **0.842 ms** | **6.32×** |
| **CyBSSRDF Balanced × CoopVec (Inline M1)** | **0.591 ms** | **5.96×** | **0.966 ms** | **5.51×** |
| CyBSSRDF Tiny × CoopMat (Batch+M1) | 1.160 ms | 3.04× | 2.420 ms | 2.20× |
| CyBSSRDF Tiny × DP4a (Batch+M1) | 1.693 ms | 2.08× | 3.466 ms | 1.54× |
| CyBSSRDF Balanced × CoopMat (Batch+M1) | 2.030 ms | 1.73× | 3.251 ms | 1.64× |
| CyBSSRDF Balanced × DP4a (Batch+M1) | 2.798 ms | 1.26× | 4.130 ms | 1.29× |
| CyBSSRDF Tiny × FP16 (Inline M1) | 2.847 ms | 1.24× | 5.014 ms | 1.06× |
| CyBSSRDF Ultra × CoopMat (Batch+M1) | 3.693 ms | 0.95× | 6.653 ms | 0.80× |

### 3. GPU Frame Time — AMD Radeon(TM) Graphics (Integrated iGPU, CoopMat + DP4a + BDA)

Baker throughput: **9.4 – 11.0 M Random-Walks/s** (3.5× faster than CPU).

| Method / Preset × Backend | 1080p (`1920×1080`) | Speedup vs RW | 1440p (`2560×1440`) | Speedup vs RW |
|---------------------------|--------------------:|--------------:|--------------------:|--------------:|
| Random-Walk 16-bounce (GT) | 140.234 ms | 1.00× | 248.600 ms | 1.00× |
| Analytical Burley (dipole) | 8.903 ms | 15.75× | 15.777 ms | 15.76× |
| **CyBSSRDF Tiny × CoopMat (Batch+M1)** | **79.203 ms** | **1.77×** | **139.498 ms** | **1.78×** |
| **CyBSSRDF Balanced × CoopMat (Batch+M1)** | **114.960 ms** | **1.22×** | **228.576 ms** | **1.09×** |
| CyBSSRDF Tiny × DP4a (Batch+M1) | 121.184 ms | 1.16× | 241.327 ms | 1.03× |
| CyBSSRDF Tiny × FP16 (Inline M2) | 124.303 ms | 1.13× | 220.110 ms | 1.13× |

### 4. Numerical & Physical Verification Summary

- **2D Mixture PDF Integral**: `1.000000` (tolerance `±1e-3`)
- **Burley Radial Integral**: `0.829999` vs `rho = 0.830000`
- **Analytical vs Central Finite-Diff Gradient**: `maxRelErr = 8.75e-4` (full loss), `2.45e-3` (energy penalty active)
- **GPU vs CPU `dL/dOutput` Parity**: `maxAbsErr = 2.98e-8`
- **CPU vs GPU Inference Parity**: FP16 / Inline BDA / Inline Buffers `0.00029`, CoopVec / CoopMat `0.00064` (RTX 3090) / `0.00169` (AMD), DP4a `0.01172`
- **White Furnace Conservation**: `max(R + T_back) <= 0.995 < 1.0` across neural Mode 1, Mode 2, Analytical Burley, and Random-Walk

---

## Inline Slang Integration Example

```slang
import cybssrdf;
#if defined(CYBSSRDF_COOPVEC)
import cybssrdf_coopvec;
#endif

// Inside any Wavefront Path Tracing / RayGen / ClosestHit / Compute shader:
CyBssrdfSurfaceQuery q;
q.optical = cybssrdfGetMaterialPreset(CYBSSRDF_MAT_SKIN);
q.geom = localGeom; // kappa1, kappa2, thickness, thicknessAvg
q.viewLocal = viewInTangentSpace;

// 1 single inline MLP evaluation via CyNNL 0.4.0 BDA (CynnlInlineAddresses):
CyBssrdfDecodedParams dec = cybssrdfEvalInline(desc, 0u, bdaNet, q, cybssrdfDefaultDecodeConstants());

// Mode 1 (PathTraceSurrogate): sample candidate entry offset + exact MIS PDF + chromatic T_rgb
CyBssrdfPathTraceSample s = cybssrdfSamplePathTrace(dec, cybssrdfReferenceMfp(q.optical), u0, u1, u2, u3);

// Mode 2 (RealTimeEval): direct backlit translucency + adaptive multi-radius filter weights
CyBssrdfRealTimeResult rt = cybssrdfEvalRealTime(dec, cybssrdfReferenceMfp(q.optical));
```
