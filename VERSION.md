# RayXel version notes

[English](VERSION.md) · [Français](VERSION.fr.md) · [README](README.md)

## Engine 0.2.0

- [Windows x64 installer and portable edition](https://github.com/MrMybal/RayXel/releases/tag/v0.2.0) with the viewer, CLI, offline manual and updates from **Aide → Rechercher des mises à jour**.
- Wavefront, ReSTIR PT and DI/GI sample bright HDRI regions directly. High-contrast skies can take longer per frame. DI/GI can still underestimate light behind thin surfaces.
- Light selection accounts for estimated contribution. Per-triangle materials affect transparency and caustics. Two-sided lights emit caustics from both faces.
- The viewer fits finished frames to the resized window and reports EXR and denoising errors. The C API adds `rxContextSetSceneBounds` for larger scenes.

### Other changes since 0.1.0

- Updated Cy libraries. [vendor/VERSIONS.txt](vendor/VERSIONS.txt) lists the copied commits and `scripts/sync_vendor.py` repeats the copy.
- CyNM neural materials in Wavefront path tracing, with the **Matériaux neuronaux** scene.
- CyNDL Game starts with trained weights and can correct the image with traced paths (`ndl_start`, `ndl_correction`).
- ReSTIR DI/GI no longer darkens contacts and the underside of spheres. Its direct lighting and first bounce remain 0.8 to 1.5 % darker than path tracing on the test scene.
- Reorganized viewer menu with passes, tone mapping, exposure and bounces. Changing the display no longer restarts a finished image.
- Lossless EXR compression. The Cryptomatte manifest contains the identifiers that are written in the image.
- The C interface reports invalid parameters and provides `RX_TONEMAP_FILMIC`.
- A program can open several RayXel contexts at once. Before, it crashed if only one of the two enabled Vulkan validation.
- Blender exports the right geometry for instanced collections and no longer brightens sRGB textures.

## Blender 0.4.0 and Unreal 0.6.4

- The [Blender extension](plugins/blender/rayxel) exports the World image, intensity and Z rotation. Lamp power now follows the scene unit scale. Replace the whole ZIP to keep the RXS 26 record and worker compatible.
- The [Unreal plugin](plugins/unreal/RayXel) refreshes changed landscapes, reports failed saves and cleans up old temporary scenes. Above 16 instances, it skips per-placement material baking. See the [plugin guide](plugins/README.md).

## Known limitations

- The Blender bridge requires perspective cameras without shift and supports a subset of materials. Unreal previews the level in the editor. It does not replace the game renderer or Movie Render Queue.
- [CyNDOF 0.1.0](vendor/cyndof/README.md) is experimental. Noise can remain in focus at low sample counts. The PT mode supports at most two lens samples at QHD and one at 4K.
- ReSTIR DI/GI computes a single indirect bounce. The Cy3DGNE network tints dark areas and stays off in Neural-Lab.
- Neural-Lab can change the appearance of glass and metal. Compare it with the same framing in Wavefront before using the result for a final image.
