---
id: exports
title: Save images and passes
description: Find captures, preserve an EXR and reproduce an image from PowerShell.
section: RayXel
order: 3
revision: 2
---

## From the viewer {#viewer}

Press **S** to write `rayxel_capture.exr`, `rayxel_capture.hdr` and `rayxel_capture.ppm` in `%LOCALAPPDATA%\RayXel` for an installation, `UserData/data` for a portable copy, or the working directory for a source build. Custom presets live in the corresponding `mods` subfolder. Copy or rename the files before pressing **S** again. The comparison divider is only displayed on screen. The CyNDL PNG capture command uses `captures/CyNDL/`.

Use the multilayer EXR for compositing. Start with Combined and compare RawCombined when present. Available guides depend on the pipeline. Inspect albedo, normal and depth before filtering an edge.

```image
{"id":"ambre","src":"assets/ambre.png","alt":"The Ambre studio scene with three reflective bottles and golden caps","controls":"minimal"}
```

## From PowerShell {#cli}

The examples use a source build. In the installed or portable folder, replace `.\build\win64-clang-release\` with `.\` and choose a writable output path such as `preview.png`. The CLI uses the Cornell or Showcase scene. This command writes a PNG for review and an EXR for compositing, without the additional HDR and PPM files.

```powershell
.\build\win64-clang-release\rayxel_cli.exe --scene showcase --preset balanced --width 512 --height 512 --spp 128 --no-hdr --no-ppm --png build/preview.png --exr build/shot.exr
```

For the studio scenes, run the viewer without a window. The frame count controls how many steps run before saving. For a different look, change the mod and keep the scene and resolution fixed.

```powershell
.\build\win64-clang-release\rayxel_sandbox.exe --headless --scene jade --mod mods/CyNDOF-PT.rxmod --frames 8 --width 640 --height 360 --png build/jade.png
```
