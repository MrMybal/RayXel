<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual (open locally)</a><br>
      <a href="https://github.com/MrMybal/CyNM">Repository</a><br><br>
      <sub>README</sub><br><a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyNM</strong><br>Cy Neural Materials</td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.3.1</strong></a></p>
      <p><sub>Distribution</sub><br>Source build</p>
    </td>
  </tr>
</table>

<h1 align="center">CyNM — Cy Neural Materials</h1>

CyNM is an engine-independent C++20 material library for renderer developers. Distill your materials, or four procedural references, into compact networks, evaluate PBR parameters once per raster pixel, or evaluate a reciprocal neural BRDF per path-tracing bounce. The optional Vulkan 1.3 runtime uses Slang and an application-owned device.

> **0.3.1 · Source distribution**
>
> Build from source and validate the chosen backend on your target hardware. Read the [version notes and representation limits](VERSION.md). CyNM 0.3.1, its CyNNL 0.4.2 dependency and the CyDoc 0.2.0 documentation reader have separate versions.

[![Actual GPU sphere renders: reference, parametric mode, BRDF mode and GGX fallback in raster and path rendering](assets/screenshots/comparison.png)](assets/screenshots/comparison.png)

## Use CyNM in a renderer

**NeuralParametric** predicts fourteen bounded PBR values from UV, view direction and LoD. Reuse those parameters for every light at the pixel. **NeuralBrdf** uses symmetric directional features and bounded positive modulation of an analytic envelope. Its cosine/GGX guide has an exact mixture PDF; a path estimator is unbiased for the represented CyNM BRDF. Distillation still introduces approximation error relative to its reference.

The built-in car paint, iridescent velvet, brushed metal and woven cloth require no external assets. Their parametric and reciprocal BRDF appearances are related contracts, not identical functions. The current compact reference graphs do not demonstrate a neural speed advantage. See [performance context](Documentation/Documentation.html#/en/performance) and the [raw RTX 3090 measurements](benchmarks/rtx3090.csv).

## Features

- CPU-only `cynm::core` and `cynm::bake`, with no Vulkan, Slang, Python, CUDA or PyTorch requirement.
- CPU/GPU distillation through unmodified CyNNL 0.4.2: MultiResGrid2D (periodic, no seam between tiles), SH2, OneBlob, Adam, EMA and optional QAT.
- Bake your own material: derive from `MaterialSource` and write one function, its BRDF ([guide](Documentation/Documentation.html#/en/baking)). The envelope and the fallback are fitted for you.
- Adjustable grid: 64 cells per tile for smooth materials, 256 for flakes and threads, up to 1024. The quality report says how much of the pattern is kept.
- Vulkan FP16, DP4a, CoopMat and CoopVec inference through CyNNL batch kernels, indirect counts and live zero-copy BufferSlices or device addresses for inline Slang, with one interface for the common and CoopVec paths.
- Versioned `.cynm` assets with CRC32, embedded `.cynnl`, fallback PBR values, an energy envelope and a fitted sampling guide.
- Tiny 2×16, Small 2×32 and Medium **3×64** profiles. Medium keeps 3×64 so existing assets stay valid; CyNNL also accepts width 48.
- Exact cosine/GGX sampling, analytic fallback, benchmark CSVs and comparative PPM sphere exports.

---

## Installation

Use a C++20 compiler, CMake 3.23+ and Ninja. Vulkan builds also need a Vulkan 1.3 device/driver and Slang; CPU builds do not. Windows users should start from a Visual Studio x64 developer prompt. No prebuilt CyNM application download is provided.

Clone CyNNL next to CyNM, or set `CYNNL_DIR` to an existing checkout, 0.4.2 or later (or configure with `-DCYNM_FIND_CYNNL=ON` and `CMAKE_PREFIX_PATH` pointing at an installed CyNNL 0.4.2):

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNM.git
cd CyNM
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
build/cpu-release/cynm-bake --backend cpu --reference car-paint --mode brdf --output paint.cynm
```

On Windows, executables have the `.exe` extension. CyNNL is consumed by `add_subdirectory` without copying or modifying its code. The headless configuration fetches no optional GPU/test dependencies. The [build guide](Documentation/Documentation.html#/en/quickstart) explains the options and platform scope.

<details>
<summary>Vulkan build, integration and rendering commands</summary>

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release --parallel
ctest --preset vk-release
build/vk-release/cynm-bake --backend gpu --all --output materials
build/vk-release/cynm-bench --backend gpu --csv gpu.csv
build/vk-release/cynm-bench --backend gpu --render-only --dump-images out/raster --spp 1024
build/vk-release/cynm-bench --backend gpu --render-only --dump-images out/path --renderer path --spp 256
```

CyNNL discovers or fetches its pinned Vulkan-Headers, volk and Slang dependencies. To use an installed compiler, pass `-DCYNNL_SLANGC_PATH=/path/to/slangc`. `CYNM_VK_DEVICE` selects a case-sensitive device-name substring for CLI/tests. It does not choose the device provided by an engine.

```cmake
set(CYNM_ENABLE_VULKAN OFF CACHE BOOL "") # optional CPU-only integration
add_subdirectory(path/to/CyNM)
target_link_libraries(my_renderer PRIVATE cynm::core) # or cynm::bake / cynm::vk
```

With an installed CyNNL (`-DCYNM_FIND_CYNNL=ON`), `cmake --install` also provides `find_package(CyNM 0.3 CONFIG COMPONENTS vk)`.

Follow the [integration contracts](Documentation/Documentation.html#/en/integration) for asset lifetime, CPU worker isolation and Vulkan synchronization. Public headers live under `include/cynm/`; public shader modules live under `shaders/public/`.

</details>

## Read the manual

Clone or download the repository and open **`Documentation/Documentation.html`** in a browser. Keep its complete `DocData/` directory. Reading needs no Node.js, server, CDN or account. GitHub's file viewer does not run the HTML reader.

The complete English/French manual covers baking, the four references, raster and path integration, Vulkan batching, inline shaders, container layout and troubleshooting. Technical agent guidance is a separate `Documentation/DocAI.md` sidecar. CyDoc 0.2.0 is a documentation dependency, not a C++ runtime dependency.

---

## License

CyNM uses the [MIT license](LICENSE). Preserve the applicable third-party notices when distributing dependencies or the generated reader.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | C++ neural inference/training; required |
| [Vulkan-Headers 1.4.350](https://github.com/KhronosGroup/Vulkan-Headers) | [MIT / Apache-2.0 notices](https://github.com/MrMybal/CyNNL/tree/main/third_party) | Optional Vulkan build headers |
| [volk 1.4.350](https://github.com/zeux/volk) | [MIT](https://github.com/MrMybal/CyNNL/tree/main/third_party) | Optional Vulkan loader |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/releases/tag/v2026.23.1) | [MIT and component notices](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | GPU shader compiler at build time |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Documentation tools and distributed reader |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [MIT notices](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Documentation compilation, highlighting and bundling |

## References and links

- [English manual — open the downloaded HTML](Documentation/Documentation.html#/en/overview)
- [Version notes](VERSION.md)
- [Source repository](https://github.com/MrMybal/CyNM) · [Issue tracker](https://github.com/MrMybal/CyNM/issues)
- Conceptual background: [Zeltner et al.](https://arxiv.org/abs/2305.02678), [Weinreich et al.](https://arxiv.org/abs/2311.16121). No paper implementation or pretrained weights are included.
