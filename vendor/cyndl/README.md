<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual</a><br>
      <a href="https://github.com/MrMybal/CyNDL">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNDL</strong><br><sub>Cy Neural Deferred Lighting</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.3.0</strong></a><br><strong>SOURCE DISTRIBUTION</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNDL — Cy Neural Deferred Lighting</h1>

CyNDL is a C++20 library for rendering engines. It learns the lighting of visible surfaces from path-traced samples and reconstructs a linear HDR image from a G-buffer. The host supplies primary visibility. A CPU implementation and an optional Vulkan backend share the same model configuration.

> **CyNDL 0.3.0 requires CyNNL 0.4.x.** The revision below is 0.4.0. See the [version notes and limitations](VERSION.md) and the [issue tracker](https://github.com/MrMybal/CyNDL/issues).

<p align="center"><a href="Documentation/Documentation.html#/en/overview/compare"><img src="Documentation/DocData/assets/images/showcase.png" width="512" alt="Two-network lighting of a glass sphere and a metal panel in RayXel Showcase"></a></p>

RayXel Showcase, 512 × 512, split diffuse and specular/transmission networks. Compare the reflection in the tall panel with the [512 spp path-traced reference with OIDN](Documentation/DocData/assets/images/reference.png).

## Choose a lighting path

| Need | Start with |
| --- | --- |
| Update lighting from fresh samples | [`CpuNdlSession`](include/cyndl/core.hpp) · `OnlineLive` |
| Vary the sun and four lamps using frozen weights | [`BakeOptions`](include/cyndl/bake.hpp) · `BakedConditioned` |
| Keep transmission separate from reflection | [`QualityModel`](include/cyndl/quality.hpp) · one or two networks |
| Guide diffuse lighting and stabilize moving reflections | [`VkQualitySession`](include/cyndl/quality_vk.hpp) · optional GTAO and SSGI |

A frozen model needs no new lighting rays. It can miss detail in unseen views, occlusions and sharp highlights. The guided Vulkan profile accepts indirect light from the host. Its screen effects are off by default and use only visible neighbours.

---

## Installation

Use Git, CMake 3.23 or newer, Ninja and a C++20 compiler. The CPU build works without Vulkan. Run these commands in a new directory so your existing CyNNL workspace stays untouched.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout --detach e2d1a90b2505ab5409361ef04d010060493e0131
git clone https://github.com/MrMybal/CyNDL.git
cd CyNDL
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNDL_ENABLE_VULKAN=OFF -DCYNNL_DIR=../CyNNL
cmake --build build/cpu --parallel 2
ctest --test-dir build/cpu --output-on-failure --parallel 1
```

Create a small example snapshot on the CPU. Two training steps verify file creation. Use more steps before evaluating the lighting.

```sh
./build/cpu/cyndl-bake --backend cpu --preset lite --steps 2 --batch 64 --spp 1 --output build/cpu/example.cyndl
```

## Integrate with CMake

With the two source trees next to each other, add CyNDL from your parent project and link your existing target. For a CPU-only application, set `CYNDL_ENABLE_VULKAN=OFF` during configuration.

```cmake
add_subdirectory(CyNDL EXCLUDE_FROM_ALL)
target_link_libraries(renderer PRIVATE cyndl::core)
```

For offline training, link `cyndl::bake`. For Vulkan 1.3 or later, link `cyndl::vk`. The host owns the device, command buffers and submission. Put Slang 2026.23.1 on PATH or set `CYNNL_SLANGC_PATH` to the compiler executable.

```sh
cmake -S . -B build/vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNDL_ENABLE_VULKAN=ON -DCYNNL_DIR=../CyNNL
cmake --build build/vk --target cyndl_vk --parallel 2
```

The [Cyveyl prototype](integration/cyveyl/README.md) uses the Cyveyl 2.7 sources and the Cyprisme 0.9 package to compute opaque lighting.

Open [Documentation.html](Documentation/Documentation.html#/en/overview) from a local checkout with the adjacent `DocData` folder. GitHub displays the HTML source. The offline reader includes a [C++ example](Documentation/Documentation.html#/en/quickstart/example), a [Vulkan walkthrough](Documentation/Documentation.html#/en/vulkan/record) and an [interactive image comparison](Documentation/Documentation.html#/en/overview/compare).

---

## License

CyNDL is distributed under the [MIT license](LICENSE).

| Component | License and notices | Scope |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/e2d1a90b2505ab5409361ef04d010060493e0131/LICENSE) | Network training and inference |
| [Vulkan-Headers 1.4.350](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT](https://github.com/MrMybal/CyNNL/blob/e2d1a90b2505ab5409361ef04d010060493e0131/third_party/vulkan-headers/LICENSE.md) | Optional Vulkan headers through CyNNL |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/e2d1a90b2505ab5409361ef04d010060493e0131/third_party/volk/LICENSE.md) | Vulkan loading through CyNNL |
| [Slang 2026.23.1](https://github.com/shader-slang/slang) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/master/LICENSE) | Shader compilation |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Manual generation and reader |
| marked, PrismJS, esbuild | [Component notices](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Documentation tools and syntax highlighting |

## References

- [Path tracing and CyNDL timings](docs/comparaison-pt.csv) · [GPU configurations](docs/benchmarks.csv)
- [Implementation notes in French](docs/implementation.fr.md)
- [RayXel game preset](integration/game/CyNDL-Jeu.rxmod) · [Reflection preset](integration/CyNDL-Reflets.rxmod) · Requires a compatible RayXel build.
