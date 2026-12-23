# CyNCC 0.1.0 sample measurements

These are the original measurements for the glass sphere, gold ring and water scene. Results depend on the driver, hardware, scene, resolution and training history. Use the same settings for each comparison. The totals cover the caustics passes only.

Ces mesures d’origine concernent la scène avec la sphère de verre, l’anneau doré et l’eau. Les résultats varient selon le pilote, le matériel, la scène, la résolution et l’historique d’entraînement. Gardez les mêmes réglages pour chaque comparaison. Les temps cumulés portent uniquement sur les passes de caustiques.

[Build instructions](../README.md) · [Instructions de compilation](../README.fr.md) · [Benchmark](main.cpp) · [Visual comparison](../tests/vulkan/test_caustic_validation_vk.cpp)

```sh
ctest --test-dir build/vk-release -V
./build/vk-release/bench/cyncc-bench --iters 10 --dump-images out/ppm
```

## CPU reference

The initial CPU run reported mean far-field leakage of `3.63 × 10⁻⁶`. The motion case measured a decrease from 6.50 to 0.15 at the old location and an increase from 0.000137 to 13.22 at the new location. These values describe that run of the [sample scenes](../tests/cpu/test_caustic_cpu.cpp).

## CPU and GPU parity

(`cyncc-tests-vulkan`)
Maximum absolute difference against the CPU FP32 reference.

| Backend / Mode | RTX 3090 (subgroup=32) | AMD Radeon (subgroup=64) |
| :--- | :---: | :---: |
| Mode 1 Wavefront — `fp16` | `8.34e-6` | `5.29e-6` |
| Mode 1 Wavefront — `dp4a` | `8.19e-4` | `7.86e-4` |
| Mode 1 Wavefront — `coopmat` | `7.42e-5` | `1.88e-4` |
| Mode 1 Wavefront — `coopvec` | `8.33e-5` | N/A |
| Mode 2 Inline Slang (`FP16` Buffers & BDA) | `8.34e-6` | `5.29e-6` |
| Mode 2 Inline Slang (`CoopVec` BDA) | `8.33e-5` | N/A |

## Image quality against a 10-million-photon reference
Evaluated on the full combined scene (`384×256` in `cyncc-tests-vulkan`, `960×640` in `cyncc-bench`).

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

Full online pipeline breakdown (**65,536 photons/frame**, `TracePhotons` + `Accumulate & Resolve` + `CyNNL Online Train` + `Mode 3 Query`).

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

**1080p inference scaling (RTX 3090, `Balanced`)**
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

**1080p inference scaling (AMD Radeon, `Balanced` full query)**
`fp16` `243.103 ms` → `dp4a` `97.029 ms` (2.5×) → **`coopmat` `60.810 ms`** (4.0× over FP16).
