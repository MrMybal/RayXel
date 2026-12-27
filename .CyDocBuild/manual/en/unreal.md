---
id: unreal
title: Unreal Engine
description: Render directly in a level viewport, adjust quality and save a multilayer EXR.
section: RayXel
order: 5
revision: 8
---

## Prepare the plugin {#install}

Use the build matching your Unreal Engine version, starting with 5.5. After [building RayXel](doc:overview#start), point `UE_ENGINE_ROOT` at the engine installation containing the `Engine` folder. For 5.5 run the following in PowerShell.

```powershell
.\scripts\build-ue.ps1 -Version 5.5 -EngineRoot $env:UE_ENGINE_ROOT -Smoke
```

Close the destination project. Copy `RayXel.uplugin`, `Binaries`, `Resources` and `Source` from `build/ue-5.5/Plugins/RayXel` into `Plugins/RayXel` in the project. Substitute the correct engine version in the path. Keep the plugin and its `Resources/Runtime` folder from the same build. Version 0.6.4 requires Niagara, the matching worker and the matching shaders. Enable RayXel in **Edit → Plugins** and restart the editor if requested. A different BuildId requires recompiling against that engine.

## Render in the level viewport {#preview}

1. Open a level with visible static meshes or terrain. In a perspective viewport, open **View Modes** (usually labelled **Lit**) and enable **RayXel**. A counter appears at the bottom. Navigate, select actors and use the editor gizmos as usual.
2. Open **Window → RayXel**. **Wavefront PT** starts at native viewport resolution (up to 8.29 million pixels) with 64 samples per pixel and six bounces. **Open Image Denoise** runs when accumulation finishes. Select **ReSTIR PT** for interactive navigation. Turn off **CyNKP native** to trace half the width and height in that mode.
3. Leave **Sync actor edits automatically** checked to follow mesh additions, moves and deletions, material and light edits, poses and particles. Uncheck it to freeze the scene and let the image converge. **Render / Sync level** forces a full refresh. Exposure and focus respond live. Pilot a Cine Camera and enable **Use piloted Cine Camera** to use its optical settings.
4. **Save multilayer EXR** writes `Saved/RayXel/RayXel_<id>/RayXel.exr` under the project. Copy the file before saving again in the same session.
5. Closing the settings tab keeps the viewport rendering. **Pause** freezes the image. Disable **RayXel** in the same menu or press **Stop** to return to Unreal. For a separate, fixed 16:9 image, enable **Separate preview only**, choose a resolution and click **Render / Sync level**.

In viewport mode RayXel disables the 3D scene pass for the selected perspective view, including during **Pause**. Unreal still handles input, picking, the interface and presentation. RayXel draws simplified transform guides. **Stop** or a view mode change restores Unreal rendering. Other views, PIE, packaged games and Movie Render Queue remain independent. **Separate preview only** leaves Unreal rendering enabled.

With the source checkout and a prepared UE 5.5 lab, open `RayXel-Studio-UE.cmd` and click **Render / Sync level**. The temporary studio is rebuilt on launch in RayXelLab. To build and open it from PowerShell, run `.\scripts\build-ue.ps1 -Version 5.5 -EngineRoot $env:UE_ENGINE_ROOT -StudioOpen`. Replace `-StudioOpen` with `-Studio -Panel` to compare against the Unreal Path Tracer on a DXR-capable machine. Look for `StudioUnreal.png`, `StudioRayXel.png`, `RayXelOutdoorPT.png` and `RayXelViewport.png` in `build/ue-5.5/Saved`. Open `Comparaison-PT.html` in the same folder and drag the divider to compare both pairs of captures.

Open `RayXel-Cour-UE.cmd` for the arcade courtyard. Compare procedural stone, reflections and the Niagara fountain in the same viewport. To regenerate the paired captures, replace `-StudioOpen` with `-Courtyard -Panel` and open `build/ue-5.5/Saved/Comparaison-Cour-PT.html`. Both scenes use transient assets. The lab enables DXR for its Unreal reference only.

## Check the level export {#materials}

After **Render / Sync level**, check the panel for baked materials, terrain components, sky type and fallbacks. The initial sync may take time while Unreal compiles shaders. Sync again after painting or sculpting terrain, reimporting assets, loading cells, changing pipelines or changing import settings. An edit that triggers no editor notification can also require a manual sync.

The Vulkan worker keeps the level resident. A transform edit sends one matrix per changed object. A pose update sends positions and normals for the affected sections. Lighting updates resend lights and rebuild the sky when needed. A visible change restarts accumulation. Updates over 64 MiB use a temporary file. Resizing the view, modifying terrain or reclaiming memory after many replacements can trigger a full reload.

- **Bake complex materials** evaluates opaque, masked and translucent graphs, including base color, normals, occlusion, roughness, metallic, opacity and emissive patterns. For supported world-position or vertex-dependent static materials the exporter evaluates each placed section on its render mesh, using its lightmap UVs as the output atlas. Use a non-overlapping UV layout. **Bake size (px)** ranges from 64 to 2048. Large world-space sections use up to twice the resolution, capped at 2048. Camera, time, local-space effects, animated displacements and unsupported nodes can differ.
- **Landscape** exports loaded terrain geometry, normals and holes at quad resolution. With material baking enabled, Unreal groups layer colors, roughness and metallic into texture atlases for each terrain proxy, up to 2048 pixels per side. Load the cells you need before syncing large worlds. The default repeating ground grid uses linear-space mipmaps to reduce distant aliasing.
- **Lights** respect attenuation radius, indirect lighting intensity and shadow casting. Rectangular lights cast soft shadows and stay visible in reflections. Non-refractive translucent surfaces transmit a fraction of direct light. Sky Light tint and intensity affect illumination independently of the visible HDR sky.
- **Sky Atmosphere** captures six HDR sky views at the camera position during synchronization and after sky edits. The capture excludes scene meshes. RayXel uses that environment for lighting, reflections and the background, and applies atmospheric transmittance to the sun. When a part of that sky stands out, such as a glow or bright clouds, RayXel aims light samples at it: the image is the same with less noise. An analytic sky takes over if capture is unavailable. Distance haze remains approximate.
- **Use viewport exposure at start** reads the last Unreal exposure once. Adjust **Exposure multiplier** as light conditions change. **Ambient light** adds a constant component, initially zero. **Filmic display** uses a film curve for the viewport. Turn it off for AgX. The EXR remains scene-linear.

- **Volumetric cloud sky** uses a 1024 × 512 HDR sky when the Unreal cloud capture succeeds. When the atmospheric sun casts cloud shadows, RayXel compares two captures with and without clouds to estimate optical depth. Wavefront PT and ReSTIR PT sample extinction through the layer along sun rays. Layer altitude and depth give approximate parallax. Resync for wind or large camera moves. Flying through a cloud or evaluating arbitrary volume graphs at each ray step is unsupported. An analytic sky is available if capture fails.
- **Animated skinned meshes** samples poses already evaluated by the editor up to 30 times per second. It skins LOD 0 using CPU-readable weights and bones. Morph targets, cloth and GPU deformers are excluded.
- **Niagara sprites and ribbons** reads the simulation up to 15 times per second, with a combined limit of 16,384 sprites and ribbon segments per system. RayXel groups ribbon points by ID and link order, then follows width, twist and the HDR color gradient. With material baking enabled, the exporter samples the renderer material’s emissive or base color and opacity on a UV square up to 256 px wide. The worker applies particle colors and alpha live. A soft sprite or a plain strip stands in if the bake is unavailable. Mesh renderers, dynamic material parameters, custom ribbon geometry and shader effects driven by particle age or depth are not reproduced. GPU readback can stall or return no particles.
- A mesh section with no assigned material uses the engine default surface. Scalar and vector inputs include instance overrides. Simple **Specular** inputs control dielectric reflectance. **Translucent** with refraction disabled uses straight-through transmission and respects single-sided coverage. Refractive surfaces use OpenPBR. Baked UV0 opacity travels in the color texture’s alpha channel. Screen effects and additive blending remain approximate.

The exporter supports loaded static meshes, ISM and HISM instances and conventional geometry available for Nanite.
