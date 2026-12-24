# CyNDL 0.3.0

[Français](VERSION.fr.md) · [README](README.md) · [MIT](LICENSE)

This source tree declares version 0.3.0 in [CMake](CMakeLists.txt). It requires CyNNL 0.4.x, for example [0.4.0](https://github.com/MrMybal/CyNNL/tree/e2d1a90b2505ab5409361ef04d010060493e0131). The offline reader is built with CyDoc 0.2.0.

## Lighting paths

- The classic model exposes two RGB lobes. View-direction snapshots use v1. The experimental reflection-direction encoding uses v2.
- Quality v3 adds transmission, with a choice of one network or separate diffuse and specular/transmission networks. The guided profile adds direct and indirect diffuse targets in v4 and a view-independent diffuse network in v5.
- The guided Vulkan path supports temporal reconstruction, a reflection guide and optional GTAO and SSGI. The host provides all scene-specific samples, motion and optional probe estimates.
- The Vulkan quality session accepts several frames in flight. The host signals a change of lighting to it, so that the correction by traced samples follows the new light.

## Since 0.3.0

These changes keep the version number, the snapshot format and the training data format.

- At Half and Quarter, the classic path evaluates by itself each pixel that no low-resolution point can light. Cables and poles in front of the sky were black in places. `reconstruct` now expects these predictions after those of the reduced image, in the order of the new `thinPixels`. In Vulkan they count towards `VkOptions::maxInferBatchSize`: beyond it they stay black, as before. This costs 0.14 ms at 1080p on an RTX 3090.
- The quality session finds a moving object again in the last frame if the host supplies the new `QualityFrame::displacement`, also an argument of `recordSelect`. It is optional: without it, an object that moves by more than about two pixels per frame still loses its history. Fixed surfaces seen at a low angle now keep theirs, 100 % instead of 9 % on a floor from 15 to 40 m, with nothing to change in the host.
- A quality session takes 172 bytes per pixel at Half instead of 328, besides its networks, and 240 at Full. That is 341 MiB instead of 649 at 1080p, and the resolve pass takes 1.0 ms instead of 2.0 on an RTX 3090. The history holds half floats, and the inference buffers follow the number of predictions: they are allocated by the first `recordLighting` and can grow later. `deviceBytes` follows them.
- A surface or a sample that is not finite costs the quality session one frame. It could leave a lasting spot in the history before. `hdr` and `radiance` still show it in that frame, `reconstructed` does not.
- `save` reports a snapshot that could not replace the file of that name. It returned as if it had succeeded, with the old file still in place.
- The device must have the `scalarBlockLayout` feature enabled: the programs use the scalar layout. `Headless` now asks for it, and needs the CyNNL that has `HeadlessHostOptions::scalarBlockLayout`.

## Limits

Quality profiles require OnlineLive. Saved weights are for inference. They do not include optimizer state. Profiles and encodings must match on load. Screen effects can lose contributions outside the frame. The image comparison uses a fixed view and cannot establish stability in motion.

The source distribution includes sample presets. RayXel and Cyveyl are separate applications. Their executables and trained models are outside this distribution.

[Report an issue](https://github.com/MrMybal/CyNDL/issues) with the model settings, renderer, resolution and reproduction steps.
