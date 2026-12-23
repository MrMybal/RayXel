# Cy3DGNE 0.1.0

Status: source distribution. No packaged binary release is provided by this
repository at this version. CyDoc 0.2.0 is the documentation tool version;
CyNNL 0.4+ is a separate dependency.

## Available in the sources

- C++20 CPU enhancement and model serialization.
- Optional Vulkan 1.3/Slang enhancement, recording into a host-owned context.
- Bounded 13-channel residuals from a four-level, 48-feature G-buffer pyramid.
- Independent structure/tone controls, temporal history and model blending.
- CPU/GPU distillation CLI, demonstration scene and benchmark image exports.
- English/French offline manual generated with CyDoc 0.2.0.

## Unreleased

Corrections of the audit of 2026-12-22. Same `.cy3dgne` format; existing models still load.

- **B1, the network follows the brightness of the scene.** The additive
  residuals are absolute amounts of light, learnt on a scene of a given
  brightness: with the light ten times lower, the corrections exceeded the
  image and most pixels became negative. `GbufferView` and `VkGbufferViews`
  have a new field, `exposureScale` (default 1): the multiplier that brings
  `baseColorHDR` to the brightness of the training, in practice the exposure
  of the host before tone mapping. The features, the analytical mode, the
  composition, the history and the training loss use it, on the CPU and on the
  GPU; the output stays in the units of the input. The relative error is then
  the same from x0.01 to x100. It sits beside `depthToMeters` and not in
  `EnhanceParams`, because the pyramid, the feature extraction and the loss
  only receive the views. **A host must set it**: with the default value, a
  dark scene is still wrong.
- **B1, the output is never negative.** The composition stops at 0, with or
  without `exposureScale` (the exact passthrough is unchanged). **Results
  change** for the pixels that were negative. The training loss keeps the value
  before this limit, so that a negative prediction still has a gradient.
  `composeEnhancedPixel` has a new last argument, `exposureScale`, 1 by default;
  the Slang function has an overload.
- **B2, an invalid pixel stays where it is.** A NaN or infinite value in the
  G-buffer entered the residuals, then the history, which spread it: one pixel at
  frame 2 gave 3,843 invalid pixels at frame 23. The analytical mode was
  affected by every field; the neural mode too, by the depth and the normal. Every
  value that is not finite is now replaced when it is read, on the CPU and in the
  shaders (rules in `cy3dgne/core/types.hpp`), a history that is not finite is
  ignored, and the output is always finite. An infinite sky depth gives exactly
  the same image as a sky at 1,000 km. The features of the CoopMat path, which
  were not checked, are covered too. **Results change** only for invalid inputs and
  for depths beyond 1,000 km. The exact passthrough still copies its input.
- **O1, the GPU residuals take half the memory.** The four residual buffers of a
  Vulkan session store half floats: 32 bytes per pixel instead of 64. A session
  goes from 328 to 200 bytes per pixel (680 to 414 MB at 1080p, 2.7 to 1.7 GB
  in 4K). The factors are stored as their distance to 1, where half floats are
  the most precise: over 60 moving frames, with a history weight up to 0.98, the
  image differs from the 32-bit one by at most 0.06 of a 1/255 display step. The
  passes are faster too: at 1080p on an RTX 3090, stabilization 0.47 ms instead of
  0.85 and composition 0.20 instead of 0.30.
  **The content of `rawResidualsBuffer()` and `stabilizedResidualsBuffer()`
  changes**: one `PackedResidual` per pixel, read with `unpackResidual()` in C++ or
  `cy3dgneUnpackResidual()` in Slang. The CPU session keeps 32-bit residuals.
- **A1, training on images of an engine.** New `.cy3pair` file: the G-buffer of one
  frame and its reference image, written with `saveTrainingPair()` and read by
  `cy3dgne-train --pairs` and `--val-pairs` (files or folders;
  `cy3dgne/train/training_pair.hpp`). Reference pixels that are not finite, or
  excluded with `w <= 0`, are not learned. During the training the light of the scene
  varies from x0.01 to x100 (`DistillConfig::lightMin`, `lightMax`; `--light-min`,
  `--light-max`). On a view that was not learned and at x0.01, without any exposure
  from the host, the relative error went from 1 (raster) to 421 before; it goes to
  0.28 now. **Results change:**
  - a model trained by the tool differs from before, and is about 2 dB less precise
    at the light of its training frames (27.5 dB instead of 29.5, raster 21.7). When
    the host always gives a correct `exposureScale`, a narrower range such as
    `--light-min 0.25 --light-max 4` gives most of it back (29.1 dB);
  - the default is 2,000 steps instead of 250 (about 5 s on an RTX 3090, 30 s on
    the CPU);
  - the metrics of the summary, of `DistillReport` and of the `.cy3dgne` file are
    now the mean over validation views, which are never learned. The built-in scene
    keeps one view apart, `--pairs` its last pair unless `--val-pairs` is given.
    `DistillReport::validationViewCount` is 0 when no view was kept apart, and
    `neuralTrainingView` gives the fit to a learned view;
  - `evaluateQualityMetrics()` takes an `exposureScale`, 1 by default;
    `GbufferStorage` carries `depthToMeters` and `exposureScale`;
  - the built-in scene writes **view-space** normals, as the G-buffer contract asks.
    It wrote world normals: **models trained on it before learned a wrong
    convention and are to be retrained**.
- **B3, the stabilization stays on when the camera moves fast near a surface.** The
  depth of the history was compared with the current depth: at 6 m/s, 30 fps and 2 m
  from a wall the history was entirely rejected, at 60 fps half of it. New
  `GbufferView::previousDepth` and `VkGbufferViews::previousDepth`, computed from the
  current and previous cameras by `previousDepthTransform()`
  (`cy3dgne/core/temporal.hpp`): the history is compared with the depth that the point
  had in the previous camera. The remaining noise is then that of a still camera
  (0.755 of the raw noise instead of 1; 0.748 when still). A surface that moves with the
  camera is still accepted. The default is a camera that did not move: **a host that
  gives nothing keeps its previous result, and the defect**.

## Known limitations

- No model trained on frames of an engine is provided yet: the pairs have to be
  captured by the engine first.
- The SSIM variant of the summary is nonstandard.
- GPU paths depend on enabled device features and model compatibility.
- Installed CyNNL packages without `cynnl::vk_headless` omit Vulkan tests and
  benchmarks. Source integration provides that target.
- No binary compatibility or platform certification is declared here.

There is no separate confirmed-bug list in these notes. Report reproducible
problems through [GitHub Issues](https://github.com/MrMybal/Cy3DGNE/issues).
