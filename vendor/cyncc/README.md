<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Offline manual</a><br>
      <a href="https://github.com/MrMybal/CyNCC">GitHub</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNCC</strong><br>
      <sub>C++20 · Vulkan · Slang</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br><strong>SOURCE ONLY</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNCC — Cy Neural Caustics Cache</h1>

CyNCC is a C++20 library for rendering the light patterns cast by glass, water and polished metal. It learns from photon hits as a scene changes. A path tracer can query the cache at a diffuse hit, and a deferred renderer can composite it over a G-buffer.

> **0.1.0 · Source distribution**
>
> Start with the CPU example or build the Vulkan benchmark to reproduce the images below. Read the [version notes and integration limits](VERSION.md).

[![Light focused by a sphere, a gold ring and a water surface on a checkerboard floor](Documentation/DocData/assets/cyncc_combined_30f.png)](Documentation/DocData/assets/cyncc_combined_30f.png)

*The sample scene after 30 frames with the Ultra preset and 65,536 photons per frame.*

## From photons to a shading query

Trace photons from the light through one or more reflections or refractions. At the diffuse surface, record each hit’s position, normal and RGB flux. CyNCC estimates irradiance on two spatial scales and trains a small [CyNNL](https://github.com/MrMybal/CyNNL) network. Samples from unlit regions help the network learn where the pattern ends.

| Single frame · 65,536 photons | CyNCC · frame 30 | Reference · 10 million photons |
| --- | --- | --- |
| [![Individual colored photon hits](Documentation/DocData/assets/raw_photons_64k.png)](Documentation/DocData/assets/raw_photons_64k.png) | [![Continuous arc learned inside the ring](Documentation/DocData/assets/cyncc_combined_30f.png)](Documentation/DocData/assets/cyncc_combined_30f.png) | [![Light tracing reference for the same scene](Documentation/DocData/assets/gt_caustics_10M.png)](Documentation/DocData/assets/gt_caustics_10M.png) |

Compare the bright arc inside the ring. The reference uses a much larger photon budget to show the shape that the cache estimates over time. The [manual](Documentation/Documentation.html#/en/compare/reference) includes a movable divider and two views of the moving water.

## Choose an integration

| Path | Entry point | Use it for |
| --- | --- | --- |
| CPU | [`CpuNccSession`](include/cyncc/core/cpu_session.hpp) | Train, inspect or save a cache without a GPU. |
| Vulkan queue | [`recordQueryIndirect`](include/cyncc/vk/session.hpp) | Batch diffuse hits and add their contributions to HDR pixels. |
| Inline Slang | [`cynccEvalInlineDevice`](shaders/public/cyncc.slang) | Evaluate a single hit in your shader using a device address. |
| Raster | [`recordRasterCaustics`](include/cyncc/vk/session.hpp) | Sample a G-buffer at full, half or quarter resolution per axis. |

Start with `Balanced`. Choose `Lite` for a smaller network and one training step per frame, or `Ultra` for a larger network. See [preset settings](Documentation/Documentation.html#/en/tuning/presets) and [sample measurements](bench/RESULTS.md).

---

## Installation

Use a C++20 toolchain with a C compiler, Ninja and CMake 3.25+ for the presets. On Windows, use an x64 developer prompt. The CPU build needs CyNNL 0.4.0 and works without a Vulkan SDK. The GPU path requires a compatible Vulkan 1.3 driver and the Slang compiler.

Clone both projects into the same parent directory.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNCC.git
cd CyNCC
```

To read the manual after cloning, open [Documentation.html](Documentation/Documentation.html#/en/overview) in a browser. Keep the entire `Documentation/` folder together. GitHub’s file view shows the HTML source.

## Build and run

### CPU

```sh
cmake --preset cpu-release
cmake --build build/cpu-release --parallel
ctest --test-dir build/cpu-release --output-on-failure
```

Try the [complete CPU example](Documentation/Documentation.html#/en/cpu/example). To use another CyNNL checkout, pass its absolute path as `-DCYNNL_DIR=...` during configuration.

### Vulkan

```sh
cmake --preset vk-release
cmake --build build/vk-release --parallel
ctest --test-dir build/vk-release --output-on-failure
./build/vk-release/bench/cyncc-bench --dump-only --dump-images out/ppm
```

On Windows the executable is `cyncc-bench.exe`. Set `CYNNL_SLANGC_PATH` to select a local `slangc` and `CYNNL_FETCH_SLANG=OFF` to disable automatic compiler downloads. The benchmark writes eight PPM images. Omit `--dump-only` to include timing measurements.

### Link your engine

Place CyNCC and CyNNL under `external/`. For CPU only, configure with `-DCYNCC_ENABLE_VULKAN=OFF`.

```cmake
add_subdirectory(external/CyNCC)
target_link_libraries(my_engine PRIVATE cyncc::core)
```

For Vulkan, enable that option and link `cyncc::vk`. The [build guide](Documentation/Documentation.html#/en/build/link) also covers installed CyNNL packages.

---

## License

CyNCC uses the [MIT license](LICENSE). Keep the applicable dependency notices with redistributions.

| Library · source | License · terms | Scope |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | CPU and GPU networks, training and inference |
| [doctest 2.4.11](third_party/doctest/doctest.h) | [MIT](third_party/doctest/LICENSE.txt) · [Boost 1.0](https://www.boost.org/LICENSE_1_0.txt)¹ | Tests only |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/vulkan-headers/LICENSE.md) | Optional Vulkan build headers from CyNNL |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/volk/LICENSE.md) | Vulkan loader through CyNNL |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/master/LICENSE) | Vulkan shader compilation with slangc 2026.23.1 |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Manual generation and distributed reader |
| [Marked](https://github.com/markedjs/marked) | [MIT + Markdown](Documentation/DocData/assets/licenses/marked.txt) | Build-time Markdown parsing |
| [Prism](https://github.com/PrismJS/prism) · [esbuild](https://github.com/evanw/esbuild) | [MIT](Documentation/DocData/assets/licenses/prismjs.txt) · [MIT](Documentation/DocData/assets/licenses/esbuild.txt) | Build-time highlighting and reader bundling |

¹ The doctest header credits portions of Catch and lest under the Boost Software License.

## References

[Offline manual](Documentation/Documentation.html#/en/overview) · [C++ headers](include/cyncc) · [Slang modules](shaders/public) · [Benchmark](bench/main.cpp) · [Issues](https://github.com/MrMybal/CyNCC/issues)
