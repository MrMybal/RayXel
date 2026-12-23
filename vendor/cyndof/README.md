<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Offline manual</a><br>
      <a href="https://github.com/MrMybal/CyNDOF">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNDOF</strong><br>Cy Neural Depth of Field
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.0</strong></a> · <strong>EXPERIMENTAL</strong></p>
      <sub>Source build · Windows x64</sub>
    </td>
  </tr>
</table>

<h1 align="center">CyNDOF — Cy Neural Depth of Field</h1>

CyNDOF is a C++20 library for developers adding depth of field to a renderer. Work from a sharp HDR frame or preserve individual lens samples from a path tracer. Compare a deterministic analytic estimate with a small frozen CyNNL network on the same input.

> **Experimental · 0.1.0**
>
> The supplied models were trained on synthetic two-plane scenes. Realtime misses the quality target. The sampled mode improves both error measures in these scenes with history enabled. The standalone GPU filter matches the CPU on two devices. The renderer integrations remain unverified on the GPU. See [version notes and limitations](VERSION.md).

[![Three views of a wire, HDR highlights and newly visible background, with five CPU estimates and references](results/crops.en.svg)](results/crops.en.svg)

The first row shows a sharp wire in front of defocused lights. The bottom row shows the background coming into view. The RayXel column is a CPU implementation of its reference filter. Open [the comparison](results/compare.html) locally to move the divider, step through the focus change or compare lens budgets.

## Choose a path

| Available data | Mode | Weights |
|---|---|---|
| Sharp linear HDR with axial depth and optional motion | Neural Realtime | [8–16–16–3](models/rt.json) |
| Individual lens contributions at 1, 2 or 4 samples per pixel | Neural Path Tracing | [8–32–32–3](models/pt.json) |

Realtime estimates foreground coverage and reprojects foreground and background separately on the CPU. The sampled path evaluates each contribution before a symmetric reduction. An accumulated lens image alone cannot recover the individual rays.

## Features

- Signed circle of confusion in pixels, circular and polygonal apertures, history rejection and exposure correction.
- Explicit analytic fallback, strict model loading and per-pixel diagnostics.
- CPU lab for capture, replay, small training runs and comparisons. Optional Vulkan 1.3 compute backend.

---

## Installation

For the **manual**, download or clone the repository and open [Documentation/Documentation.html](Documentation/Documentation.html#/en/overview) with its adjacent `DocData` folder. The CyDoc 0.2.0 reader works offline. GitHub displays the HTML source in its file viewer.

For the **library**, use a C++20 compiler, CMake 3.23 or later, Ninja and CyNNL 0.4.x sources. The CPU core has no engine or graphics SDK dependency. The example uses a fresh pair of sibling checkouts and pins the CyNNL revision used for the weights.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout --detach e2d1a90b2505ab5409361ef04d010060493e0131
git clone https://github.com/MrMybal/CyNDOF.git
cd CyNDOF
```

## Build and run

From a configured Windows developer shell in the CyNDOF root, build the CPU lab and replay the supplied model on a generated example.

```
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNDOF_ENABLE_VULKAN=OFF -DCYNDOF_BUILD_TOOLS=ON -DCYNDOF_BUILD_TESTS=ON
cmake --build build/cpu --parallel 2
ctest --test-dir build/cpu -L cpu --output-on-failure --parallel 1
```

```
build/cpu/cyndof_lab.exe generate build/mini.cnf
build/cpu/cyndof_lab.exe replay build/mini.cnf models/pt.cnd
```

Look for `CyNNL FP32` in the replay output. The lab writes `build/replay.ppm` and `build/replay.rgb32f`. For an existing application, use `add_subdirectory` and link `cyndof::core`. Set `CYNNL_DIR` if the dependency lives elsewhere. [CPU integration example](Documentation/Documentation.html#/en/cpu/example).

<details>
<summary>Recreate the comparison or train new weights</summary>

Python 3.10+ packages the offline comparison. Node.js checks the viewer controls. Both use their standard libraries.

```
build/cpu/cyndof_lab.exe compare
python tools/viewer.py
node tools/test-viewer.js
python tools/manifest.py
python tools/verify.py
```

The verification script reports quality gates separately from file integrity. To repeat training, first back up the supplied models and CSV files. Run `build/cpu/cyndof_lab.exe train rt` and `build/cpu/cyndof_lab.exe train pt`, then repeat the comparison and manifest commands.

</details>

<details>
<summary>Build the optional Vulkan backend</summary>

Use a Vulkan-enabled CyNNL with `slangc` on the search path. These commands compile the backend and `Resolve.spv` without opening a device.

```
cmake -S . -B build/vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNDOF_ENABLE_VULKAN=ON -DCYNDOF_BUILD_TESTS=OFF -DCYNDOF_BUILD_TOOLS=OFF
cmake --build build/vk --target cyndof_vk --parallel 2
```

Configure with `-DCYNDOF_BUILD_TESTS=ON` to compare the shader with the CPU on a Vulkan device. The test is skipped without one.

```
cmake -S . -B build/vk -DCYNDOF_BUILD_TESTS=ON
cmake --build build/vk --parallel 2
ctest --test-dir build/vk -L gpu --output-on-failure
```

The host owns synchronization, pipelines and storage. See [Vulkan recording](Documentation/Documentation.html#/en/vulkan/record).

</details>

---

## License

CyNDOF is distributed under the [MIT License](LICENSE). Third-party components retain their own licenses.

| Library and source | License and terms | Use |
|---|---|---|
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL/tree/e2d1a90b2505ab5409361ef04d010060493e0131) | [MIT](https://github.com/MrMybal/CyNNL/blob/e2d1a90b2505ab5409361ef04d010060493e0131/LICENSE) | Inference and training |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/LICENSE.md) | Optional Vulkan build headers |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/zeux/volk/blob/master/LICENSE.md) | Vulkan function loader |
| [Slang](https://github.com/shader-slang/slang) | [MIT and notices](https://github.com/shader-slang/slang/blob/master/LICENSE) | Shader compilation |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Manual generation and bundled reader |

## References and links

[Offline manual](Documentation/Documentation.html#/en/overview) · [CPU measurements](results/metrics.csv) · [Quality report in French](results/report.fr.md) · [Renderer integration](Documentation/Documentation.html#/en/hosts) · [Issues](https://github.com/MrMybal/CyNDOF/issues)
