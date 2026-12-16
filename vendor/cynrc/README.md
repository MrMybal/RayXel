<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual (local HTML)</a><br>
      <a href="https://github.com/MrMybal/CyNRC">Repository</a><br><br>
      <sub>README</sub><br><a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNRC</strong><br><sub>Cy Neural Radiance Cache</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>CyNRC 0.2.0</strong></a><br><strong>Source distribution</strong></p>
      <p><a href="https://github.com/MrMybal/CyNRC/archive/refs/heads/main.zip">Download sources</a><br><sub>C++20 · Vulkan 1.3 optional</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNRC — Cy Neural Radiance Cache</h1>

An engine-agnostic neural radiance caching library for rendering developers. CyNRC learns dynamic multi-bounce illumination online and offers CPU reference sessions, Vulkan wavefront queries, inline Slang evaluation and raster GI. It builds on [CyNNL](https://github.com/MrMybal/CyNNL) for neural encodings, MLPs, optimization and EMA.

> **Source distribution · 0.2.0**
>
> Build the library and examples from source. Read the [version notes and current limitations](VERSION.md). The offline manual uses **CyDoc 0.2.0**, separately from the CyNRC library version.

[![Actual 512 × 512 Cornell Box render using CyNRC after 30 training frames](Documentation/DocData/assets/cornell-cache.png)](Documentation/DocData/assets/cornell-cache.png)

## How it works

The host renderer traces selected training suffixes while rendering paths query the learned radiance cache. Reflectance factorization separates surface texture from the learned lighting. The engine retains geometry, material sampling, direct lighting, Vulkan ownership and submission; CyNRC resolves queries and trains the cache.

| Integration | Use |
| --- | --- |
| Wavefront path tracing | Append surface queries and accumulate cached radiance into an HDR pixel buffer |
| Inline Slang | Query synchronized FP16 or cooperative-vector weights inside a host shader |
| Raster GI | Query a G-buffer at Full, Half or Quarter resolution and reconstruct indirect lighting with depth/normal-aware bilateral upsampling |

## Features

- **Online training:** suffix target resolution, terminal bootstrap, Adam and EMA through CyNNL.
- **Spatial mapping:** AABB normalization, spherical contraction and logarithmic contraction.
- **Radiometry:** albedo demodulation/remodulation, total or indirect-only caching, finite-value filtering and HDR clamping.
- **Three presets:** Ultra, Balanced and Lite, with configurable training and memory budgets.
- **Rendering examples:** Cornell Box, moving lights, raster GI and GPU timestamp benchmarks.
- **Bilingual manual:** guides, integration contracts, public API and performance examples in English and French.

---

## Installation

This is a C++ library with source-built examples. Download or clone the full repository. To read the manual, open [Documentation/Documentation.html](Documentation/Documentation.html#/en/overview) locally and keep the complete `Documentation/` directory. GitHub’s source view does not execute the HTML reader. Reading needs no Node.js or web server.

## Source, build and required libraries

Use a C++20 compiler, **CMake 3.23+**, **Ninja** and a sibling **CyNNL** checkout. The GPU build additionally requires a Vulkan 1.3 driver and slangc 2026.23.1 (pass `-DCYNNL_SLANGC_PATH=...`, or let CyNNL's CMake detect or download it). On Windows, use a Visual Studio developer shell.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNRC.git
cd CyNRC
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release
ctest --preset cpu-release --output-on-failure
```

The CPU target `cynrc::core` needs neither Vulkan nor Slang. `cpu-debug` builds the Debug configuration and `cpu-asan` adds AddressSanitizer (plus UBSan on GCC/Clang). Link `cynrc::vk` for GPU integration. The project currently uses source targets rather than an install/export package.

<details>
<summary><strong>Vulkan build, example and benchmarks</strong></summary>

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release
ctest --preset vk-release --output-on-failure
./build/vk-release/bench/cynrc-bench --skip-bench --dump-images build/cornell --cornell-res 512
./build/vk-release/bench/cynrc-bench --only-bench
```

On Windows, use `build/vk-release/bench/cynrc-bench.exe`. CyNRC requires CyNNL 0.4.0 or later; to use an installed CyNNL package instead of the sibling checkout, pass `-DCYNRC_USE_INSTALLED_CYNNL=ON`. Set `CYNRC_VK_DEVICE` to a device-name substring for the example and GPU tests; `CYNNL_VK_VALIDATION=1` enables the Khronos validation layer and `CYNNL_VK_DISABLE=push,coopvec,coopmat` exercises the fallbacks; `CYNRC_VK_FORCE_COMMON=1` runs the GPU tests on the forced common path and `CYNRC_VK_SPIRV_FROM_DIR=1` loads CyNRC's programs from the build's SPIR-V files. `-DCYNRC_EMBED_SPIRV=OFF` builds `cynrc_vk` without embedded SPIR-V: the host gives the programs ([build manifest](docs/BuildManifest.md)). `python scripts/validate_cyngine.py` builds and tests with Cyngine's toolchain and tiers. Override the shader compiler with `-DCYNNL_SLANGC_PATH=...` when needed.

</details>

The manual contains [integration guides](Documentation/Documentation.html#/en/integration), [public API](Documentation/Documentation.html#/en/public-api) and [benchmark methodology and results](Documentation/Documentation.html#/en/performance). The documentation toolchain is described separately in [.CyDocBuild/README.md](.CyDocBuild/README.md).

---

## License

CyNRC uses the [MIT license](LICENSE). Keep the full [third-party notices](THIRD_PARTY_NOTICES.md) when redistributing relevant components.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL](https://github.com/MrMybal/CyNNL) | [MIT](licenses/CyNNL-MIT.txt) | Neural runtime; CPU and optional GPU |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](licenses/doctest-MIT.txt) | Tests only |
| [volk](https://github.com/zeux/volk) | [MIT](licenses/volk-MIT.txt) | Optional Vulkan loader |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT, per file](licenses/Vulkan-Headers-NOTICE.md) | Optional GPU headers |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 WITH LLVM-exception](licenses/Slang-LICENSE.txt) and bundled notices | Build-time compiler |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](licenses/CyDoc-MIT.txt) | Manual reader and generation |
| [marked](https://github.com/markedjs/marked) | [MIT](licenses/marked-MIT.txt) | Documentation generation |
| [Prism](https://github.com/PrismJS/prism) | [MIT](licenses/Prism-MIT.txt) | Build-time highlighting |
| [esbuild](https://github.com/evanw/esbuild) | [MIT](licenses/esbuild-MIT.txt) | Documentation bundling |

## References and links

- [English manual](Documentation/Documentation.html#/en/overview) · [Manuel français](Documentation/Documentation.html#/fr/overview)
- [Source repository](https://github.com/MrMybal/CyNRC) · [Issue tracker](https://github.com/MrMybal/CyNRC/issues)
- [Real-time Neural Radiance Caching for Path Tracing](https://research.nvidia.com/publication/2021-06_real-time-neural-radiance-caching-path-tracing) — Müller et al., SIGGRAPH 2021.
- [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) — unbounded-scene contraction background.
