---
id: overview
title: First render
description: Install the viewer and frame your first studio shot.
section: RayXel
order: 0
revision: 2
---

## Prepare Windows {#requirements}

Use Windows x64, a Vulkan 1.3 driver and a GPU with ray queries. Download the [installer](https://github.com/MrMybal/RayXel/releases/download/v0.2.0/RayXel-0.2.0-win-x64-setup.exe) and launch **RayXel** from Start. For a portable copy, extract the [entire ZIP](https://github.com/MrMybal/RayXel/releases/download/v0.2.0/RayXel-0.2.0-win-x64-portable.zip) to a writable folder and run `rayxel_sandbox.exe`.

## Open Studio Jade {#start}

1. The installed and portable viewers open on Jade. From a source checkout, use the commands below to build and open the same scene.
2. Wait for the green sphere and the glass sphere to settle. Drag with the left button to orbit, scroll to zoom and press **Home** to restore the initial framing.
3. Press **Page Up** or **Page Down** to switch scenes. Try Ambre for reflections and Focus for depth of field. Press **F12** in the viewer for this manual.

For a source build, install the Visual Studio C++ x64 tools and Windows SDK. Put CMake 3.25+, Ninja, clang-cl, lld-link and slangc on PATH. In PowerShell, start in the folder containing `CMakePresets.json`.

```powershell
.\scripts\build.ps1
.\RayXel-Studios.cmd
```

```image
{"id":"jade","src":"assets/jade.png","alt":"Studio Jade with green, copper and glass spheres on white pedestals","controls":"minimal"}
```

## Update RayXel {#update}

Save your work, then select **Aide → Rechercher des mises à jour**. CyInstaller checks GitHub, displays the changes and can restart the viewer after installation. Keep the `_cyinstall` folder next to the executable. If you have a source build, install the release separately first. Update the [Blender](doc:blender#install) and [Unreal](doc:unreal#install) plugins separately.

## Where to go next {#next}

For a moving camera, [choose a live pipeline](doc:pipelines#choose). To compare the foreground and background, [set the focus](doc:focus#target). To keep a result, [save the image](doc:exports#viewer).
