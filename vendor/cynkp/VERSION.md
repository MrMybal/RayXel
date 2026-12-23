# CyNKP 0.1.0

Source distribution. This version identifies the CMake project; CyNNL 0.4 and the CyDoc 0.2.0 documentation toolchain have independent versions.

## Included

- CPU reference and optional Vulkan/Slang compute implementations of temporal upscaling, native denoising and joint denoising/upscaling.
- Analytical fallback and neural backends, Tiny/Balanced/Ultra models, C++ training CLI and `.cynkp` format version 1.
- CyNNL split training (introduced in 0.3, built against 0.4) with externally supplied output gradients, shared inference/training KPN rules and held-out synthetic validation.
- English and French offline manuals and build/integration guidance.

## Unreleased

Corrections of the audit of 2026-12-22. Same `.cynkp` format; existing models stay valid.

- **B1, an invalid input no longer blackens the image.** One infinite pixel became NaN, and the history kept it and spread it to 40 % of the frame; an infinite sky depth did the same at once. Values that are not finite are now replaced when they are read, on the CPU and on the GPU: radiance, depth, specular hit distance, motion, reactive mask, normal and roughness (rules in `FrameInputs`). An infinite sky depth is allowed, and such a sky keeps its motion vectors. A history that is not finite is dropped. Results are unchanged for finite inputs.
- **B2, moving towards a surface keeps its history.** The depth test compared the current depth with the stored one, so a static wall approached at 6 m/s at 30 Hz lost 30 % of its history per frame and one approached at 30 m/s lost 84 %. The stored depth is now compared with the depth that the surface had from the previous camera, on the CPU and on the GPU, for both channels and in all modes. A surface that moves with the camera (cockpit, held item) still matches its current depth, so no pixel is rejected more than before. This needs the camera matrices: a Vulkan host must bind `cameraParamsBuf` and set `hasCameraMatrices` in mode 1 too, otherwise the old test applies. **Results change** when the camera moves along its axis; `expectedPrevDepth` is new in `math.hpp`.
- **O1, reprojection and prediction in one kernel.** The GPU wrote a 128-byte record per output pixel and channel, then read it back. The analytical, FP16, DP4a and CoopVec kernels now reproject their own pixel: 1012 MiB less at 1080p to 4K (2375 to 1363 MiB), and half of the session memory in modes 2 and 3. The network width (CoopVec) and the channel are specialization constants, so that a pipeline holds only what it runs. On an RTX 3090 at 1080p to 4K, the whole frame goes from 6.9 to 3.8 ms (CoopVec balanced), 5.4 to 2.2 ms (CoopVec tiny), 24.0 to 12.3 ms (FP16 balanced) and 4.3 to 1.7 ms (analytical); the first creation of the CoopVec pipeline is 2 to 4 times shorter. The CoopMat backend keeps the separate pass and its buffer. `VkPassTimings::reprojectMs` is 0 except with CoopMat: `kpnPredictFilterMs` includes the reprojection. Results are the same within rounding. A fused kernel binds up to 28 storage buffers and 100 bytes of push constants.
- **O2, a session allocates only what its mode uses.** In mode 1, the placeholder of the missing optional buffers, two A-Trous images, the A-Trous guides and a scratch buffer of output size are gone: 1363 to 825 MiB from 1080p to 4K. In modes 2 and 3, the placeholder is gone, and the A-Trous images too when `enableATrous` is false. `runFrameSync` and the CPU session no longer allocate the specular buffers in mode 1. Same results.
- **A1, temporal robustness tests** on the CPU and on the GPU: invalid pixel, infinite sky, forward and backward motion, camera cut with and without `resetHistory`, on every backend. No defect found at a cut.
- **B3, barrier between two frames in modes 2 and 3.** With A-Trous, the first pass of a frame overwrote a buffer that the last pass of the previous frame could still read. On an integrated Radeon, frames of 8x8 to 32x32 recorded back to back were wrong in every run; larger ones and an RTX 3090 did not show it. `recordFrame` now starts with a compute barrier in this case: the host needs none for the buffers of the session.

## Limits

- Build from source; this publication does not include prebuilt application binaries or pretrained model downloads.
- CyNKP requires CyNNL 0.4.x (validated with the local development checkout at revision `4b3812b8ad0faa3276dbea9f70422735d066866f`); CyNNL 0.3 and earlier are refused at configure or compile time. Build against a CyNNL 0.4 tree, not an older published branch.
- The Vulkan path requires Vulkan 1.3, a suitable Slang compiler and device support for the selected backend. Cooperative vectors are vendor-specific; an analytical or another supported neural backend can be selected.
- Synthetic-scene quality and hardware-specific timings are examples, not guarantees for an engine or every GPU. Training on representative data is the integrator's responsibility.
- One session must be externally synchronized. CPU sessions borrow their model. The Vulkan host retains device, queue and input/output-buffer ownership.
- CyNKP caps luminance in its Karis transform at approximately 2000. It does not claim global energy conservation or a convex-hull bound for the complete temporal/sharpening pipeline.

The [issue tracker](https://github.com/MrMybal/CyNKP/issues) is the place to report problems. These notes describe current limitations; they do not assert that every defect has been catalogued.
