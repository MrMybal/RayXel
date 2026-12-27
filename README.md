<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual</a><br>
      <a href="https://github.com/MrMybal/RayXel">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>RayXel</strong><br>
      <sub>Vulkan · C++20 · Slang</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Engine license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Versions</sub><br><a href="VERSION.md"><strong>Engine 0.2.0</strong><br>Blender 0.4.0 · Unreal 0.6.4</a></p>
      <p><a href="https://github.com/MrMybal/RayXel/releases/download/v0.2.0/RayXel-0.2.0-win-x64-setup.exe"><strong>Windows installer</strong></a><br><a href="https://github.com/MrMybal/RayXel/releases/download/v0.2.0/RayXel-0.2.0-win-x64-portable.zip">Portable ZIP</a> · x64</p>
    </td>
  </tr>
</table>

<h1 align="center">RayXel</h1>

RayXel is a Windows renderer for comparing progressive path tracing, ReSTIR and neural lighting in the same scene. Move the camera, split the view to inspect reconstruction, then save a multilayer OpenEXR. You can also render a Blender camera or preview a level in the Unreal Editor.

**New in 0.2.0** · RayXel now samples the bright parts of an HDRI directly. In Blender, connect an equirectangular Environment Texture to the World Background to light the scene and compare shadows. [Changes and limitations](VERSION.md)

[![Studio Jade rendered in RayXel with glass, metal and ceramic spheres](Documentation/DocData/assets/jade.png)](Documentation/DocData/assets/jade.png)

## Choose a workflow

| Goal | Launcher or preset | Try this |
| --- | --- | --- |
| Finish a still | `RayXel-Studios.cmd` | Compare a progressive Wavefront image before and after Open Image Denoise. |
| Move through the scene | `RayXel-Live.cmd` | Switch between ReSTIR DI/GI and ReSTIR PT. Press **Tab** to compare raw and reconstructed pixels. |
| Tune neural lighting | `RayXel-CyNDL-Jeu.cmd` | Change the probe budget, then press **8** for diffuse, **9** for reflections or **1** for the combined result. |
| Compare lenses | **Préréglages → CyNDOF-RT** or **CyNDOF-PT** | Rack focus between two subjects. Use **CyNDOF / diagnostic → Avant / après** to inspect the experimental reconstruction. |

The **Rendu** menu selects how light is traced. **Préréglages** loads defaults and editable [configurations](mods), including neural caches, CyNKP denoising, Cy3DGNE enhancement and CyNFI interpolation. The available modules depend on the pipeline.

[![Depth of field in the Focus scene with a sharp foreground pawn](Documentation/DocData/assets/focus.png)](Documentation/DocData/assets/focus.png)

---

## Installation

Use Windows x64 with a Vulkan 1.3 driver and a GPU that supports ray queries.

1. Run the [installer](https://github.com/MrMybal/RayXel/releases/download/v0.2.0/RayXel-0.2.0-win-x64-setup.exe) and open **RayXel** from Start, or extract the [portable ZIP](https://github.com/MrMybal/RayXel/releases/download/v0.2.0/RayXel-0.2.0-win-x64-portable.zip) to a writable folder and run `rayxel_sandbox.exe`. Both open Studio Jade.
2. Save your work and choose **Aide → Rechercher des mises à jour** to check GitHub for a newer version. Keep `_cyinstall` beside the viewer. For an existing source checkout, install the first binary release in a separate folder.
3. For Blender, install the [extension ZIP](https://github.com/MrMybal/RayXel/releases/download/v0.2.0/RayXel-Blender-Win64.zip) from disk. See the [plugin guide](plugins/README.md) for Unreal and editor updates. Update these integrations separately from the viewer.

**S** writes captures to `%LOCALAPPDATA%\RayXel` after installation or `UserData/data` in the portable folder. Look for saved presets under `mods` in that location.

## Build from [source](https://github.com/MrMybal/RayXel/archive/refs/heads/main.zip)

The source archive includes shaders, model weights and the Windows OIDN runtime. Use Windows x64, a Vulkan 1.3 GPU with ray queries, the Visual Studio C++ x64 tools and Windows SDK. Put CMake 3.25+, Ninja, LLVM (`clang-cl` and `lld-link`) and Slang (`slangc`) on PATH. From the project root in PowerShell, run the following.

```powershell
.\scripts\build.ps1 -Test
.\RayXel-Studios.cmd
```

Drag with the left mouse button to orbit. Use the wheel to zoom, **Page Up / Page Down** to change scenes and **Home** to reset framing. **F11** toggles frame time and FPS. With a local build, **S** overwrites `rayxel_capture.exr`, `.hdr` and `.ppm` in the working directory.

## Render without a window

From the installed or portable folder, run this example. For a source build, run it from `build/win64-clang-release`.

```powershell
.\rayxel_cli.exe --scene showcase --preset balanced --width 512 --height 512 --spp 128 --no-hdr --no-ppm --png preview.png --exr shot.exr
```

## Manual and integrations

Keep the entire `Documentation` folder together. Open [Documentation.html](Documentation/Documentation.html#/en/overview) locally in a browser. **F12** in the viewer opens the French edition. Switch language in the reader and use **Ctrl+K** to search.

- [Blender 4.3+](Documentation/Documentation.html#/en/blender) and [Unreal Engine 5.5+](Documentation/Documentation.html#/en/unreal) use a separate Vulkan worker. See [plugin packaging](plugins/README.md) for the local ZIP builds.
- [C API](include/rayxel/c_api.h) · [Render settings](include/rayxel/render/RenderMode.h) · [Version notes and limitations](VERSION.md)

---

## License

The RayXel engine and Unreal editor integration are available under the [MIT license](LICENSE). The Blender extension runs the engine in a separate process. Its scripts and the bundled libraries retain their own terms.

| Component | License and notices | Use |
| --- | --- | --- |
| [RayXel](include/rayxel) · [Unreal](plugins/unreal) | [MIT](LICENSE) | Engine, tools and editor panel |
| [Blender](plugins/blender/rayxel) | [GPL-3.0-or-later](plugins/blender/rayxel/LICENSE.txt) | Python extension |
| [Cy libraries](vendor) · [CyNDOF](vendor/cyndof/LICENSE) | MIT · individual LICENSE files | Rendering, neural models and reconstruction |
| [Open Image Denoise 2.5.1](vendor/oidn/doc) | [Apache-2.0](vendor/oidn/doc/LICENSE.txt) · [bundled notices](vendor/oidn/doc/third-party-programs.txt) · [DPC++](vendor/oidn/doc/third-party-programs-DPCPP.txt) · [oneTBB](vendor/oidn/doc/third-party-programs-oneTBB.txt) | Final denoising |
| Vulkan Headers · volk · VMA | [Apache-2.0 / MIT](vendor/third_party/licenses/vulkan-headers.LICENSE.md) · [MIT](vendor/third_party/licenses/volk.LICENSE.md) · [MIT](vendor/third_party/licenses/vma.LICENSE.txt) | GPU interface, loading and memory |
| tinyexr · miniz · stb · bcdec · bc7enc_rdo · astcenc | [BSD-3-Clause, MIT, Unlicense, Apache-2.0 and exceptions by file](vendor/cytexyr/third_party/licenses) | Images and texture codecs |
| Slang · doctest | [Apache-2.0 WITH LLVM-exception](vendor/cynrc/licenses/Slang-LICENSE.txt) · [MIT](vendor/cynnl/third_party/doctest/LICENSE.txt) | Shader compiler and tests |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) · marked · Prism · esbuild | [MIT](Documentation/DocData/assets/licenses) | Manual, viewer and build tools |
| [CyInstaller 0.1.1](https://github.com/MrMybal/CyInstaller/tree/6026757a0f239acae66dffa23233177b0d38a8c7) | [MIT](https://github.com/MrMybal/CyInstaller/blob/6026757a0f239acae66dffa23233177b0d38a8c7/LICENSE) | Windows setup and updates |
