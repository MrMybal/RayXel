# RayXel version notes

[English](VERSION.md) · [Français](VERSION.fr.md) · [README](README.md)

## Engine 0.1.0

This initial source publication includes the Vulkan renderer, the interactive viewer, a command-line renderer and the C interface. Select Wavefront, ReSTIR DI/GI, ReSTIR PT or CyNDL in the viewer. The [manual](Documentation/Documentation.html#/en/overview) includes camera controls, export commands and plugin setup.

## Editor plugins 0.3.0

The [Blender extension](plugins/blender/rayxel) supports camera and viewport rendering. The [Unreal plugin](plugins/unreal/RayXel) provides a live editor panel. Both use a separate worker on Windows x64. Build the archives for the target installation using the [plugin guide](plugins/README.md).

## Known limitations

- The Blender bridge requires perspective cameras without shift and supports a subset of materials. Unreal previews visible static geometry in the editor. It does not replace the game renderer or Movie Render Queue.
- [CyNDOF 0.1.0](vendor/cyndof/README.md) is experimental. Noise can remain in focus at low sample counts. The PT mode supports at most two lens samples at QHD and one at 4K.
- Neural-Lab can change the appearance of glass and metal. Compare it with the same framing in Wavefront before using the result for a final image.
