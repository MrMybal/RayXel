<table>
<tr>
<td width="32%">English · <a href="README.fr.md">Français</a><br><a href="docs/contrat.md">API contract (FR)</a></td>
<td width="36%" align="center"><strong>CyNDOF</strong><br>Cy Neural Depth of Field</td>
<td width="32%" align="right"><a href="VERSION.md">0.1.0</a> · Experimental<br>Windows x64 · C++20</td>
</tr>
</table>

# CyNDOF

CyNDOF reconstructs depth of field in linear HDR. **Neural Realtime** uses a sharp frame, depth and motion. **Neural Path Tracing** operates on individual lens contributions at 1, 2 or 4 samples per pixel. Each mode has a deterministic analytic baseline and a small frozen CyNNL network.

[Offline comparison](results/compare.html) · [Measurements (FR)](results/report.fr.md) · [Milestones (FR)](STATUS.md) · [RayXel](integration/rayxel/README.md) · [Cyveyl](integration/cyveyl/README.md)

The supplied weights are experimental. Realtime misses the quality target and increases median temporal error. The sampled mode clears both gates on two small synthetic sequences with history enabled. The first Vulkan attempt timed out. GPU parity, real path tracing quality and frame times remain unverified. Both integrations are opt-in.

## CPU build

Use CMake 3.23+, a C++20 compiler and local CyNNL 0.4.x sources. The core is independent of the engines and GPU SDKs. The Windows helper loads Visual Studio 2022 Community and clang-cl 23.1.7, CMake 4.5.1 and Ninja 1.13.2 from the adjacent toolchain tree. Omit `tools/dev.cmd` in a configured developer shell. Keep the quotes around the CyNNL argument in PowerShell.

```powershell
Set-Location -LiteralPath '.\vendor\cyndof'
tools/dev.cmd cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release '-DCYNNL_DIR=../CyNNL' -DCYNDOF_ENABLE_VULKAN=OFF -DCYNDOF_BUILD_TESTS=ON -DCYNDOF_BUILD_TOOLS=ON
tools/dev.cmd cmake --build build/cpu --parallel 2
tools/dev.cmd ctest --test-dir build/cpu -L cpu --output-on-failure --parallel 1
```

The CPU label runs optics and reconstruction. Enable training for the second test. For embedding, use `add_subdirectory` and link `cyndof::core`. Optional targets are `cyndof::train` and `cyndof::vk`. An existing `cynnl::core` target is reused.

## Reproduce the small experiment

Run from the root. Skip both training commands to retain the supplied checkpoints. Training regenerates its scenes in memory. Replay checks the raw mean and saves a float buffer and a preview. The final three commands package the viewer, exercise its controls and write the manifests with stock Python 3 and Node.js.

```powershell
build/cpu/cyndof_lab.exe generate build/mini.cnf
build/cpu/cyndof_lab.exe train rt
build/cpu/cyndof_lab.exe train pt
build/cpu/cyndof_lab.exe replay build/mini.cnf models/pt.cnd
build/cpu/cyndof_lab.exe compare
python tools/viewer.py
node tools/test-viewer.js
python tools/manifest.py
```

See the [Realtime](models/rt.json) and [sampled](models/pt.json) manifests for the feature order, splits, hashes and measurements.

## Optional Vulkan build

These commands compile the backend and shader with Slang 2026.23.1 without creating a device. GPU testing stopped at the first timeout.

```powershell
tools/dev.cmd cmake -S . -B build/vk -G Ninja -DCMAKE_BUILD_TYPE=Release '-DCYNNL_DIR=../CyNNL' -DCYNDOF_ENABLE_VULKAN=ON -DCYNDOF_BUILD_TESTS=OFF -DCYNDOF_BUILD_TOOLS=OFF
tools/dev.cmd cmake --build build/vk --target cyndof_vk --parallel 2
```

The RayXel distribution of CyNDOF and its weights use the [MIT license](LICENSE). See [models](../../models) for the two networks.
