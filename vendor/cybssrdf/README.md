<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual (open locally)</a><br>
      <a href="https://github.com/MrMybal/CyBSSRDF">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyBSSRDF</strong><br>Subsurface scattering
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a><br>Source distribution</p>
    </td>
  </tr>
</table>

<h1 align="center">CyBSSRDF</h1>

CyBSSRDF is a C++20 library for modelling how light travels through translucent objects. It learns from volumetric random walks and uses local curvature, thickness and viewing direction to estimate the light that emerges. Use it in a path tracer or a real-time raster renderer with [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL).

> **0.1.0 · Source distribution**
>
> Build from source. Read the [version notes and limitations](VERSION.md) before choosing a GPU backend.

<p align="center">
  <img src="Documentation/DocData/assets/renders/cybssrdf_pt.png" width="640" alt="Backlit skin sphere, tapered sheet and wax cylinder rendered with the Balanced network"><br>
  <sub>Balanced · PathTraceSurrogate · 32 samples per pixel</sub>
</p>

## Choose a rendering mode

The image above comes from the Vulkan benchmark. Compare the light passing through the thin sheet in the centre with the edge of the solid sphere. The [interactive comparison](Documentation/Documentation.html#/en/compare/reference) uses the same scene for the random walk, Burley and the neural model.

| Mode | What the library returns | What the renderer does |
| --- | --- | --- |
| `PathTraceSurrogate` | Tangent-plane offset, density and RGB weights from two anisotropic lobes | Probe the surface and combine samples |
| `RealTimeEval` | Two filter footprints, colour weights and backlit transmission | Filter incident light and account for visibility |
| `AnalyticalBurley` | Analytical baseline without trained weights | Evaluate the same queries without a model file |

The baker trains Tiny (2 × 16), Balanced (2 × 32) or Ultra (3 × 48) networks on five calibration shapes. Select skin, wax, marble, jade, leaf or the Universal material distribution. The resulting `.cybssrdf` file stores the network and metadata with CRC32 checks. CPU training and inference require no Vulkan, CUDA or Python.

---

## Installation

Start with CMake 3.23 or newer, Ninja, a C compiler and a C++20 compiler. On Windows use the x64 Visual Studio developer shell. Clone both projects side by side in a fresh directory. The pinned CyNNL revision matches CI.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout --detach e2d1a90b2505ab5409361ef04d010060493e0131
git clone https://github.com/MrMybal/CyBSSRDF.git
cd CyBSSRDF
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
./build/cpu-release/cybssrdf-bake --backend cpu --preset tiny --material skin --steps 8 --batch 64 --output build/cpu-release/smoke.cybssrdf
```

The last command writes a small skin model after eight updates. Use it with the [C++ example](Documentation/Documentation.html#/en/cpu/example). For a meaningful visual comparison, train longer or run the benchmark.

### Read the manual offline

Keep the full `Documentation/` folder together and open [Documentation.html](Documentation/Documentation.html#/en/overview) in a browser after cloning. GitHub displays the HTML source. Use the language selector to switch between English and French.

### Integrate with CMake

Configure `CYNNL_DIR` if the dependency lives outside `../CyNNL`. When the source directory is absent, CMake looks for `find_package(CyNNL 0.4 CONFIG)`. Add CyBSSRDF with `add_subdirectory` and link the targets you use.

- [`cybssrdf::core`](Documentation/Documentation.html#/en/cpu) — CPU sessions, geometry, sampling, random walks and model I/O.
- [`cybssrdf::bake`](Documentation/Documentation.html#/en/bake) — CPU and optional Vulkan training with CyNNL output gradients.
- [`cybssrdf::vk`](Documentation/Documentation.html#/en/vulkan) — Vulkan sessions, command recording and inline Slang evaluation.

<details>
<summary>Build for Vulkan, train skin and render the benchmark</summary>

Use Vulkan 1.3 or 1.4 and Slang. CyNNL resolves `slangc` from PATH, a configured `CYNNL_SLANGC_PATH` or its pinned download on supported platforms. The scene benchmark needs buffer device addresses. It trains its own Universal models.

```sh
cmake --preset vk-release
cmake --build --preset vk-release --parallel
ctest --preset vk-release
./build/vk-release/cybssrdf-bake --backend gpu --preset balanced --material skin --steps 400 --batch 4096 --walks 32 --output skin.cybssrdf
./build/vk-release/cybssrdf-bench --dump-images build/manual-renders --spp 4 --dump-width 640
```

The benchmark writes five PPM files under `build/manual-renders`. Read the [measurements and hardware context](docs/BENCHMARKS.md). To distribute external SPIR-V, use [`vk-noembed`](Documentation/Documentation.html#/en/vulkan/external).

</details>

---

## License

CyBSSRDF uses the [MIT license](LICENSE). Keep applicable notices when distributing components.

| Library and source | License and notices | Use |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL/tree/e2d1a90b2505ab5409361ef04d010060493e0131) | [MIT](https://github.com/MrMybal/CyNNL/blob/e2d1a90b2505ab5409361ef04d010060493e0131/LICENSE) | Neural runtime and training |
| [Vulkan-Headers 1.4.350](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT](https://github.com/MrMybal/CyNNL/blob/e2d1a90b2505ab5409361ef04d010060493e0131/third_party/vulkan-headers/LICENSE.md) | Optional headers via CyNNL |
| [volk 1.4.350](https://github.com/zeux/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/e2d1a90b2505ab5409361ef04d010060493e0131/third_party/volk/LICENSE.md) | Optional Vulkan loader via CyNNL |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/releases/tag/v2026.23.1) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Shader compilation only |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Manual generation and offline reader |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | MIT · [marked and Markdown notice](Documentation/DocData/assets/licenses/marked.txt) · [Prism](Documentation/DocData/assets/licenses/prismjs.txt) · [esbuild](Documentation/DocData/assets/licenses/esbuild.txt) | Markdown, highlighting and bundling for documentation only |

## References

- [Manual](Documentation/Documentation.html#/en/overview) · [Architecture and file format](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARKS.md)
- [Slang modules](shaders/public) · [C++ headers](include/cybssrdf) · [Report an issue](https://github.com/MrMybal/CyBSSRDF/issues)
- Vicini et al., *A Learned Shape-Adaptive Subsurface Scattering Model*, SIGGRAPH 2019.
