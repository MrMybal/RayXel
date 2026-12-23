# CyNDOF 0.1.0 · Experimental

First source distribution under the [MIT License](LICENSE). The bilingual manual uses CyDoc 0.2.0. The CPU and optional Vulkan interfaces target CyNNL 0.4.x. Captures use CNF1. Model files use CNDF v1.

## Unreleased

Corrections of the audit of 2026-12-22. The CNF1 captures and the CNDF v1 models do not change, and the supplied weights stay valid.

- **B1, a slow movement no longer blurs a sharp image.** The history was read at the nearest pixel, so a movement of 0.4 px per frame mixed a shifted image with the current one: 16 to 23% of the contrast of a 6-pixel texture was lost, in both modes. It is now interpolated (Catmull-Rom, or bilinear next to another surface) between pixels of the same surface, which leaves 1 to 2%. In Realtime, a layer in focus (radius up to 0.5 px) has no history: the result is the input, and `nearHistory` or `farHistory` is 0 there. **Results change** with history when the movement is not a whole number of pixels, and in focus.
- **B2, a pixel without depth no longer spreads on the GPU.** `Resolve.slang` took depth 0 for an object against the lens, with the largest blur, while the contract says "unavailable". Such a pixel now stays as it is and does not reach its neighbours, as on the CPU. **GPU results change** where the depth is 0. Shaders that include `CyNDOF.slang` can return the new constant `ndNoDepth` from `ndCoc` to get the same behaviour; those that never return it are not affected. Checked on an RTX 3090 by the new test `gpu`. SPIR-V: compile again.
- **O1, the GPU cost follows the blur.** Every pixel read all its neighbours up to the cap, even in a sharp image. With the new optional `VkFrame::work` memory (`workBytes()`, about 1 MiB at 1080p, 21 MiB when blocks of 4 pixels are used), `record` first finds what can reach each tile of 8 pixels, and sharp pixels stop there. Above `VkFrame::exactRadius` (8 px by default), the filter reads blocks of 2 then 4 pixels: the light is kept, the edge of the bokeh is slightly softer, and a point can move by up to 1.5 px. On an RTX 3090 at 1080p, analytic filter:

  | Cap | In focus | Near object on a sixth | All blurred |
  |---|---|---|---|
  | 7 px | 1.3 to 0.13 ms | 1.3 to 0.37 ms | 2.2 to 2.6 ms |
  | 12 px | 3.5 to 0.23 ms | 3.5 to 0.69 ms | 3.8 to 2.8 ms |
  | 24 px | 11.4 to 0.31 ms | 11.9 to 0.56 ms | 15.3 to 1.5 ms |
  | 64 px | 82 to 0.33 ms | 81 to 2.3 ms | 110 to 7.7 ms |

  **API**: the pipeline layout needs `VkSession::pushBytes` (84) bytes of push constants instead of 68, and `Resolve.spv` must be compiled again. Without work memory the results do not change. Shaders that include `CyNDOF.slang` and call `ndSpatial` keep their results and their cost; `ndGather` is the new entry for those that know what reaches a pixel.
- **O2, a faster CPU filter.** The distance and the shape of the blades come from a table instead of `hypot`, `atan2` and `cos` for every neighbour, each tile of 8 pixels knows the near blur that really reaches it, and the rows run on the threads of CyNNL. `prepare` at 640x360 goes from 335 to 56 ms with a disk and from 1342 to 55 ms with 6 blades on one thread, then 19 ms on 8 threads. The results are the same, bit for bit, whatever the number of threads. `CpuSession` therefore uses the thread pool of CyNNL, or the executor of the host: `cynnl::setThreadCount(1)` or `CYNNL_THREADS=1` keeps everything on the calling thread.
- **A1, the GPU filter is compared with the CPU.** The test `gpu` runs `Resolve.slang` with depths at 0, infinite, very close and sloping through the focus, 0 and 3 to 7 blades, bright points on the borders, 1, 2 and 4 samples, with and without the models. The largest difference is 2% of the tolerance of the contract. One was found and fixed: with blades, the CPU reduced the weight of the pixel itself when its radius was below 1 px. **CPU results change** slightly there.
- `VkSession` can take the device functions of the host (`VolkDeviceTable`, last argument of the constructor) instead of the global functions of volk.
- **B3, the bokeh of a near object has the right orientation.** In front of the focus, the image of the aperture is turned by half a turn. The filter drew it like the background, which shows with an odd number of blades: the overlap with traced rays goes from 83 to 99% with 5 blades and from 90 to 98% with 7. **Results change** on the CPU and on the GPU for near objects with an odd number of blades. SPIR-V: compile again.
- **B4, a save that fails keeps the previous file.** `saveModel` and `writeCapture` wrote straight into the final file: an interruption or a full disk left an unreadable model or capture in place of the good one. They now write `<name>.part` beside it, then rename it. The formats do not change.

## Known limitations

- The Realtime checkpoint misses the 10% spatial improvement target and increases median temporal error on both reserved scenes.
- With history, the per-sample model reduces log error by 13.99–33.22% against the analytic baseline on the two synthetic sequences. At 1 spp without history the median temporal error increases.
- The training set uses analytic visibility and direct light. Indirect transport, glass and real scenes require further evaluation.
- `Resolve.slang` is checked on an RTX 3090 and on an integrated Radeon, without the validation layers. The first RayXel attempt timed out, for a reason that is still unknown: at that size, the filter takes less than a millisecond. The host integrations are unverified on the GPU and remain experimental.

[Getting started](README.md) · [Measurements](results/metrics.csv) · [Français](VERSION.fr.md)
