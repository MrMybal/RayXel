<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual (open locally)</a><br>
      <a href="https://github.com/MrMybal/CyNPG">Repository</a><br><br>
      <sub>README</sub><br><a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyNPG</strong><br>Cy Neural Path Guiding</td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.2.0</strong></a><br>Source distribution</p>
      <p><a href="https://github.com/MrMybal/CyNPG/archive/refs/heads/main.zip">Download sources</a><br><sub>C++20 · Slang · Vulkan 1.3</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNPG — Cy Neural Path Guiding</h1>

CyNPG is an engine-independent C++20 and Slang library for online neural path guiding. It decodes CyNNL predictions into spherical von Mises–Fisher mixtures and combines them with an analytic BSDF through defensive one-sample MIS. It is intended for developers integrating guiding into a path tracer.

> **0.2.0 · Source distribution**
>
> Build from source and choose a backend for your device. Read the [version notes and limitations](VERSION.md). A stable/alpha/beta designation has not been established. CyNNL 0.4 and the CyDoc 0.2.0 reader are separate components.

[![Independent reference, BSDF and CyNPG in the indirect door scene](assets/screenshots/door-comparison-en.png)](assets/screenshots/door-comparison-en.png)

## Use CyNPG in a renderer

The host supplies scene queries, its BSDF and the incident radiance returned by traced rays. CyNPG queries a learned proposal and trains from those observations after the frame. Always use the full generating mixture PDF in rendering throughput; learning clamps affect the proposal only.

- **CPU:** `CpuNpgSession`, stable vMF math, analytic KL derivatives and a GPU-free reference path.
- **Vulkan:** `VkNpgSession` records direct or GPU-count indirect work in the host's command buffer, on the host's shared `cynnl::vk::VkContext`. The host owns the device, queue and fences; uploads, downloads, resets and train-state readbacks have `record…` forms with host-owned staging, and `setWeightsFrozen` / `recordReset(seed)` give reproducible frames.
- **Slang:** `import cynpg;` supplies sampling/PDF/MIS and inline guide queries on the live EMA network, through bound buffers or one device address (`cynpgGuideInline`); `import cynpg_coopvec;` is the cooperative-vector variant with the same functions.
- **Neural implementation:** CyNNL 0.4 supplies encodings, fused MLP inference, split training (external KL gradient), Adam and EMA. Inference and training capacities are separate.
- **Door scene:** two analytic rooms, an indirect opening, moving geometry, PPM exports and GPU timestamps.

| Preset | Encoding | Hidden MLP | Lobes |
|---|---|---|---|
| Lite | HashGrid 6×2, 2^13; optional TriangleWave | 2×32 | 4 |
| Balanced | HashGrid 8×2, 2^14 + SH2 | 2×64 | 4 |
| Ultra | HashGrid 10×2, 2^15 + SH2 | 3×64 | 8 |

The [English/French manual](Documentation/Documentation.html#/en/overview) includes CPU integration, Vulkan ownership/synchronization, public shader interfaces, estimator contracts and online training. Clone or download the repository and open `Documentation/Documentation.html`; GitHub's file viewer does not execute this offline reader.

---

## Installation

Use a C++20 compiler, CMake 3.24+ (3.25+ for the presets) and Ninja. Windows users should use an x64 Visual Studio developer shell. The CPU build needs neither Vulkan nor Slang. Vulkan needs a 1.3 device with the features used by the selected CyNNL backend.

### Get the source

Keep CyNNL beside CyNPG, or pass `-DCYNNL_DIR=/path/to/CyNNL`:

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout e2d1a90b2505ab5409361ef04d010060493e0131
git clone https://github.com/MrMybal/CyNPG.git
cd CyNPG
```

### CPU build

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

An explicit headless configuration accepts `-DCYNPG_ENABLE_VULKAN=OFF`.

<details>
<summary>Vulkan build and CMake integration</summary>

```sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --preset vk-release
```

CyNNL uses an installed shader compiler or fetches its pinned Slang distribution. Pass `-DCYNNL_SLANGC_PATH=/path/to/slangc` to choose one. The first Vulkan configuration normally needs network access. `-DCYNPG_EMBED_SPIRV=OFF` builds `cynpg_vk` without embedded SPIR-V: the host gives the programs (`cynpg::vk::SpirvLibrary`, written to `build/.../spirv/`); see the [build manifest](docs/BuildManifest.md), which also lists what an engine compiling the sources itself needs (`CYNPG_CYNGINE_STRICT`, `CYNPG_CYNGINE_TIER`, `scripts/validate_cyngine.py`).

```cmake
set(CYNNL_DIR "/path/to/CyNNL" CACHE PATH "")
set(CYNPG_ENABLE_VULKAN OFF CACHE BOOL "")
add_subdirectory(external/CyNPG)
target_link_libraries(renderer PRIVATE cynpg::core)
# Enable Vulkan and link cynpg::vk for GPU command recording.
```

Or install CyNPG (CyNNL from `CYNNL_DIR` is installed into the same prefix) and import the package:

```sh
cmake --install build/vk-release --prefix /opt/cyngine
```

```cmake
find_package(CyNPG 0.2 CONFIG REQUIRED)   # finds CyNNL 0.4 itself
target_link_libraries(renderer PRIVATE cynpg::vk)
# Shaders importing cynpg: cynnl_add_slang_shader(... INCLUDE_DIRS "${CYNPG_PUBLIC_SLANG_DIR}")
```

</details>

## Run the benchmark

```sh
cynpg-bench --size 64 --gt-spp 1024 --frames 45 --dump-images output/cpu
cynpg-bench --vulkan --size 256 --gt-spp 1024 --frames 45 --alpha .75 --train-batch 32768 --train-steps 2 --dump-images output/gpu
cynpg-bench --vulkan --throughput --dump-images output/timing
```

`CYNPG_VK_DEVICE=NVIDIA` or `AMD` selects an adapter in tests/benchmarks. See the [benchmark guide](Documentation/Documentation.html#/en/benchmarks) for image names, timing columns and additional modes.

## Integration limits

CoopVec inference accepts up to 64 outputs, so CyNPG's 32/48 padded outputs can run on CoopVec when the device supports it; inspect the actual backend. Inline FP16 has high per-ray register/stack cost, and large integrated-GPU workloads can exceed real-time budgets. Shaders importing `cynpg_coopvec` carry about 7 MB of SPIR-V; on a driver cache miss they take minutes to compile, so keep a pipeline cache between runs.

Current presets guide radiance; roughness is reserved metadata. Zero-count (or non-finite) training steps are skipped on the GPU by CyNNL: weights, Adam, EMA and step counters do not move. Handle delta BSDF events outside the continuous-density API. Details are in the [version notes](VERSION.md) and [sampling contract](Documentation/Documentation.html#/en/sampling/mis).

---

## License

CyNPG uses the [MIT license](LICENSE). Keep applicable third-party notices when distributing dependencies or the complete `Documentation/` folder.

| Library · source | License · terms | Use / scope |
|---|---|---|
| [CyNNL 0.4](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | External neural runtime; CPU and optional GPU |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/zeux/volk/blob/master/LICENSE.md) | Optional Vulkan loader via CyNNL |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [MIT / Apache-2.0 notices](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309/LICENSES) | Optional headers; MIT option available |
| [Slang](https://github.com/shader-slang/slang) | [MIT and component notices](https://github.com/shader-slang/slang/blob/master/LICENSE) | Build-time compiler, not linked by CyNPG |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Documentation generation and distributed reader |
| marked, Prism, esbuild | [MIT notices](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Documentation compilation, highlighting and bundling |

The library runtime has no Node.js, Python, PyTorch or CUDA dependency. Node.js 22+ is used only to regenerate the manual. [Third-party notices](THIRD_PARTY.md) describe distribution scope.

## References and links

- [Manual — open the downloaded reader](Documentation/Documentation.html#/en/overview)
- [Version notes](VERSION.md)
- [Source repository](https://github.com/MrMybal/CyNPG)
- [Issue tracker](https://github.com/MrMybal/CyNPG/issues)
- [Neural Parametric Mixtures for Path Guiding — Dong, Wang and Li](https://neuropara.github.io/)
- [Stable vMF sampling — Jakob](https://www.mitsuba-renderer.org/~wenzel/files/vmf.pdf)
