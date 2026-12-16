---
id: unreal
title: Unreal Engine
description: Build the editor plugin and save a level preview as a multilayer EXR.
section: RayXel
order: 5
revision: 1
---

## Prepare the plugin {#install}

Use the build matching your Unreal Engine version, starting with 5.5. After [building RayXel](doc:overview#start), point `UE_ENGINE_ROOT` at the engine installation containing the `Engine` folder. For 5.5 run the following in PowerShell.

```powershell
.\scripts\build-ue.ps1 -Version 5.5 -EngineRoot $env:UE_ENGINE_ROOT -Smoke
python scripts/package_plugins.py --unreal 5.5
```

Close the destination project. Extract the matching archive from `dist` into its `Plugins` folder. Check for `Plugins/RayXel/RayXel.uplugin` and keep `Resources/Runtime` together with `Binaries` and `Source`. Enable RayXel in **Edit → Plugins** and restart the editor if requested. A different BuildId requires recompiling against that engine.

## Preview a level {#preview}

1. Open a level with visible static meshes and a perspective viewport. Choose **Window → RayXel**.
2. Select the resolution and pipeline, then **Render / Sync level**. Move the viewport camera. To use its optical settings, pilot a Cine Camera and enable **Use piloted Cine Camera**.
3. Sync again after editing geometry, lighting, materials or the pipeline. **Pause** suspends requests. **Stop** releases the GPU session.
4. **Save multilayer EXR** writes `Saved/RayXel/RayXel_<id>/RayXel.exr` under the project. Copy the file before saving again in the same session.

This preview runs in the editor. PIE, packaged games and Movie Render Queue keep their existing renderer. Nanite uses available conventional geometry. Animated characters, Landscape, Niagara and complex material graphs are outside this preview.
