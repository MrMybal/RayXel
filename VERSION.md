# RayXel version notes

[English](VERSION.md) · [Français](VERSION.fr.md) · [README](README.md)

## Engine 0.1.0

This initial source publication includes the Vulkan renderer, the interactive viewer, a command-line renderer and the C interface. Select Wavefront, ReSTIR DI/GI, ReSTIR PT or CyNDL in the viewer. The [manual](Documentation/Documentation.html#/en/overview) includes camera controls, export commands and plugin setup.

### Since the first publication

- Updated Cy libraries. [vendor/VERSIONS.txt](vendor/VERSIONS.txt) lists the copied commits and `scripts/sync_vendor.py` repeats the copy.
- CyNM neural materials in Wavefront path tracing, with the **Matériaux neuronaux** scene.
- CyNDL Game starts with trained weights and can correct the image with traced paths (`ndl_start`, `ndl_correction`).
- ReSTIR DI/GI no longer darkens contacts and the underside of spheres. Its direct lighting and first bounce remain 0.8 to 1.5 % darker than path tracing on the test scene.
- Reorganized viewer menu with passes, tone mapping, exposure and bounces. Changing the display no longer restarts a finished image.
- Lossless EXR compression. The Cryptomatte manifest contains the identifiers that are written in the image.
- The C interface reports invalid parameters and provides `RX_TONEMAP_FILMIC`.
- A program can open several RayXel contexts at once. Before, it crashed if only one of the two enabled Vulkan validation.
- Blender exports the right geometry for instanced collections and no longer brightens sRGB textures.

## Editor plugins 0.3.0

The [Blender extension](plugins/blender/rayxel) supports camera and viewport rendering. The [Unreal plugin](plugins/unreal/RayXel) provides a live editor panel. Both use a separate worker on Windows x64. Build the archives for the target installation using the [plugin guide](plugins/README.md).

## Known limitations

- The Blender bridge requires perspective cameras without shift and supports a subset of materials. Unreal previews visible static geometry in the editor. It does not replace the game renderer or Movie Render Queue.
- [CyNDOF 0.1.0](vendor/cyndof/README.md) is experimental. Noise can remain in focus at low sample counts. The PT mode supports at most two lens samples at QHD and one at 4K.
- ReSTIR DI/GI computes a single indirect bounce. The Cy3DGNE network tints dark areas and stays off in Neural-Lab.
- Neural-Lab can change the appearance of glass and metal. Compare it with the same framing in Wavefront before using the result for a final image.
