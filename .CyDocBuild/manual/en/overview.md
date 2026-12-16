---
id: overview
title: First render
description: Build the viewer and frame your first studio shot.
section: RayXel
order: 0
revision: 1
---

## Prepare Windows {#requirements}

Use Windows x64 with a Vulkan 1.3 driver and a GPU that supports ray queries. Install the Visual Studio C++ x64 tools and Windows SDK. Make CMake 3.25 or newer, Ninja, clang-cl, lld-link and the Slang compiler (`slangc`) available on PATH.

## Open Studio Jade {#start}

1. Open PowerShell in the folder containing `CMakePresets.json` and run the two commands below in order. The first compiles the shaders and the engine. Keep the models and shaders alongside the checkout.
2. Wait for the green sphere and the glass sphere to settle. Drag with the left button to orbit, scroll to zoom and press **Home** to restore the initial framing.
3. Press **Page Up** or **Page Down** to switch scenes. Try Ambre for reflections and Focus for depth of field. Press **F12** in the viewer for this manual.

```powershell
.\scripts\build.ps1
.\RayXel-Studios.cmd
```

```image
{"id":"jade","src":"assets/jade.png","alt":"Studio Jade with green, copper and glass spheres on white pedestals","controls":"minimal"}
```

## Where to go next {#next}

For a moving camera, [choose a live pipeline](doc:pipelines#choose). To compare the foreground and background, [set the focus](doc:focus#target). To keep a result, [save the image](doc:exports#viewer).
