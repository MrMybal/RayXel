# CyTexyr Version History

## Unreleased

Corrections of the library audit of 2026-12-22 (numbers of its sheet). The `.cytex` format stays
1.0. "Cook again" marks the textures whose cooked bytes change.

- **B2** - An infinite or NaN texel no longer blackens the mips around it. Mips, `resizeImage`,
  HDRI <-> cubemap, gamut conversion and the cooker (color images) count NaN as 0 and infinities,
  or magnitudes above 1e18, as +-65504. Mip 0 of `generateMipmaps` is still kept as is. Cook again:
  HDR images with infinite texels.

- **B3** - `preserveAlphaCoverage` no longer thins foliage. Among the alpha scales that give the wanted
  texel count it kept the smallest, which brought opaque texels down to the cutoff: with hard 0 / 1
  alpha every mip came out at 0.5 and bilinear filtering lost the edges (50 % -> 44 % -> 38 % on
  16-pixel stripes). Alpha is now left alone when it already gives the count, otherwise the
  threshold goes halfway between the last covered texel and the first uncovered one. Cook again:
  textures cooked with `preserveAlphaCoverage`.

- **B6** - `resizeImage`, hence `maxDimension`, keeps every channel in the range of the source as the
  mips do. The reduction of an HDRI no longer leaves black texels around strong lights. Direct
  `resizeImage` calls lose their overshoot too. Cook again: textures reduced by `maxDimension`.

- **B1** - `ThreadPoolJobSystem::parallelFor` can no longer wait forever. A worker that woke up after
  the end of its batch could take part in the next one with a stale index: one task run twice, and a
  completion count that never matched. Hosts with their own `IJobSystem` were not concerned.

- **B4** - A legacy 32-bit DDS without alpha mask (`X8R8G8B8`, `X8B8G8R8`) loads opaque: its unused
  byte, often 0, was read as alpha. API: new `ContainerInfo::opaqueAlpha`, for hosts that read the
  byte ranges by themselves. Cook again: textures that come from such files.

- **B5** - A DDS without DX10 header (DXT1, DXT5, RGBA8...) does not state its color space. `loadImage`
  now assumes sRGB when the usage is `albedo` or `ui` (not for float, BC4 and BC5 formats); every other
  usage stays linear and `overrideColorSpace` still wins. The cooker used to encode such colors twice
  (grey 128 -> 188). API: new `ContainerInfo::colorSpaceStated`, false for these files, whose
  `colorSpace` stays `linear`. Cook again: albedo and ui textures that come from legacy DDS files.

- **B7** - `MipStreamer` only evicts the detail of less important textures when that makes enough room.
  Otherwise the load was given up but the detail was lost, loaded back and evicted again at every
  update (6 loads and 6 evictions per frame in a still scene).

- **B8** - The late end of a read no longer counts for another texture. `MipStreamer`: when a texture is
  removed while one of its loads is running, its handle is not given again before that load is
  reported (`onMipLoaded` or `onMipLoadFailed`, to call even after `removeTexture`). Handles stay small
  and dense, which hosts rely on to index arrays, so there is no generation in their high bits.
  `SvtPageTable` had the same defect after a new `init`, and wrote out of its arrays when the previous
  texture was larger: API, new `SvtTileRequest::generation` (give the request back unchanged).

- **O1** - An SVT cook encodes the tiled mips once, as tiles, and copies their blocks into
  `CookedTexture::image`, which still holds every mip, byte for byte as before. Its cost is now close
  to that of a classic cook (it was 1.8 times as long for a 4096 BC7 texture).

- **O3** - `MipStreamer` no longer reads a mip again and again when the desired LOD hovers around an
  integer (80 MiB in 100 frames for a 4096 texture between 0.98 and 1.02, now 0). New setting
  `MipStreamerConfig::releaseMargin`, 0.25 by default: a mip is released once the desired LOD is that
  much coarser; under memory pressure, mips kept by the margin leave first. Behavior change for hosts
  that pass fractional LODs. Integral LODs are applied as before.

- **A1** - Mips weight colors by alpha: what a transparent texel hides no longer tints the visible ones
  (green leaves 204 on transparent black: 204 at mips 2 and 4 instead of 164 and 149). New setting
  `MipSettings::alphaWeighting`, on by default for the usages `albedo` and `ui`; turn it off for
  premultiplied colors or when alpha is no opacity (`cytexyr_cli cook --no-alpha-weight`). Layers of
  constant alpha do not change by a bit. New `resizeImage` overload that takes `MipSettings` and
  reduces every layer as a mip is built; `maxDimension` uses it, with the clamp, alpha coverage and
  cube edges of the mips. Cook again: `albedo` and `ui` textures with an alpha
  that varies, and textures reduced by `maxDimension`.

- **B9** - Virtual textures: when a coarser tile stands in for the one wanted, the address is measured
  from that tile. With a mip of odd size, and at `u` or `v` = 1 for any size, the lookup could land on
  the opposite edge of the slot (thin stray lines while tiles load). `SvtPageTable::translate` and
  `svtTranslate` in `CyTexyrShared.slang`; shaders that hold a copy of this code need the same fix.

- **B10** - `maxDimension` gives the longest side exactly that size. One size in seven came out one
  texel short (564 reduced to 511 instead of 512). The other side is rounded to the nearest texel, no
  longer down, so it can gain one.

- **B11** - `maxDimension` reduces normals properly. A Toksvig map is reduced along with its image and
  the relief lost widens the roughness of mip 0; that cook failed before. Mip 0 of a reduced normal map
  is made of unit normals (mean length 0.87 before on fine relief). Cook again: normal maps reduced by
  `maxDimension`.

- **B12** - Color space, two cases. A KTX2 file with an `_SRGB` format or an sRGB transfer, but whose
  primaries are not specified, is read as `srgb` instead of `data`; an `_SRGB` format counts as sRGB
  even if the descriptor says linear. `equirectToCubemap`, `cubemapToEquirect` and `fixCubemapEdges`
  average images with the sRGB curve in linear light (black and white checkerboard: 0.735 instead of
  0.50). Linear HDR environments do not change.

- **B13** - `CytexReader`: `readMip`, `readSvtTile` and `tailSubresource` on a reader that is not open
  return an error instead of crashing. `loadImage` compares the announced image with the size of the
  `.cytex` file before allocating it (176 bytes could ask for more than 1 GiB). `readCytexAsset`,
  `readKtx2Info` and `readDdsInfo` reject a dimension that does not agree with the layers, the depth or
  the shape of the faces (a cube of one layer was accepted), and `readCytexAsset` a tiled mip in a
  file without tile size (it was divided by zero). Files written by CyTexyr are not affected.

- **C1** - Windows: a missing file whose name is not in the code page gives `notFound` instead of an
  exception (`FileReadSource::open`, `loadImage`, `saveImage`), and `imageFileFormatFromPath` returns
  `automatic` for such an extension instead of ending the program. Paths in messages are in UTF-8.

## 0.1.2 (2026-12-16)

Fixes reported by Cyngine (second handoff, 2026-12-13). No API, format or numeric change.

- `SvtPageTable`: for a texture whose size is not a multiple of the tile size (2*k*tileSize + 1
  pixels: 257, 513, 1025...), a wanted tile and the parent of a non-resident tile are now clamped
  to the grid of every mip. The last tile of a mip could name one past its row in the next mip:
  another tile's node, or past the end of the page table on the last row. Test:
  `testSvtPageTableOddSizes` (513x257, 128-texel tiles) in `cytexyr_streaming_svt_regression`.
- SIMD: `src/simd/KernelsGeneric.h` is local to each backend (anonymous namespace). Its kernels,
  instantiated with the same `ScalarV4` in the scalar, SSE2, AVX2 and AVX-512 objects, had
  external linkage and the linker kept one copy for all: possibly the AVX-512 one, an illegal
  instruction on a processor without AVX-512. New test `cytexyr_simd_linkage` reads the SIMD
  objects with `nm` (`CMAKE_NM`) and fails on any kernel instance with external linkage.
- Trace: when `CYTEXYR_TRACE` is not defined (a host that compiles the sources with its own build),
  it follows `CYINSIGHTLIB_ENABLED`. The CMake build still defines it from the `CYTEXYR_TRACE`
  option. New test `cytexyr_trace_follows_insight`.
- Validated with the Cyngine toolchain: Clang 23.1.7 (`clang-cl` on Windows, `clang++` on Linux),
  warnings as errors, Debug, optimized with and without `NDEBUG`, and `-O3` ThinLTO.

## 0.1.1 (2026-12-04)

- Optional CyInsightLib profiling with `CYTEXYR_TRACE=ON`, a shared runtime and
  application-owned sessions. Scopes and metrics cover CyTexyr's processing,
  encoding, I/O, workers and streaming; vendored code is not instrumented.
- CLI captures through `--trace <path>`, with worker shutdown before session stop.
- Instrumented CMake package dependencies and bilingual profiling documentation.
  The default build retains no profiling runtime dependency.
- Tracing pins CyInsightLib 0.1.1 (`v0.1.1`, trace format 1.1, exact version match because
  the runtime ABI is not guaranteed across versions).

## 0.1.0 (2026-11-29)

First release (`.cytex` format 1.0), implemented milestone by milestone (docs/ExecutionPlan.md):

- **Jalon 0** - CMake package (`CyTexyr::Runtime`, `ImageIo`, `Cook`, `CyTexyr`), presets, vendored
  third-party code with SHA-256 manifest, `core/` (CPU dispatch, XXH64, job system, pixel formats,
  half floats), C++20 <-> Slang SVT structs.
- **Jalon 1** - `Image`, PNG/JPG/TGA/BMP/HDR/EXR/DDS/KTX2 codecs, zero-dependency KTX2/DDS reader,
  SIMD color pipeline (sRGB, ACEScg, Rec.2020, Display P3), channel packing, HDRI <-> cubemap.
- **Jalon 2** - Mip generator: Box/Triangle/Kaiser/Lanczos3 in linear light, normal maps, Toksvig,
  alpha coverage, cube seam fix, volumes and arrays.
- **Jalon 3** - BC1/BC3/BC4/BC5/BC6H/BC7 (+ ASTC opt-in) deterministic encoders, texture cooker,
  `.cytex` writer/reader, `ITileCompressor`, `cytexyr_cli`.
- **Jalon 4** - SVT baker (128/256 tiles, 4/8 borders), `MipStreamer`, `SvtPageTable`.
- **Jalon 5** - Measurements, examples, scripts, documentation and consumer handoff.

### Repository documentation

English and French README/version notes accompany a bilingual manual built with
CyDoc 0.2.0. Open [Documentation/Documentation.html](Documentation/Documentation.html#/en/overview)
with its complete directory. It covers building, cooking, formats, streaming,
SVT, public API contracts and troubleshooting. CMake installs this manual when present.

### Limitations

- GPU resource creation, uploads and feedback rendering belong to the host renderer (Cyveyl).
- BC4/BC5 snorm and BC2 are not encodable; DDS cannot store ASTC; KTX2 supercompression
  (Basis/Zstd) is not read.
- PNG output is 8-bit; 16-bit PNG is read only.
- `CyTexyrShared.slang` was not compiled locally (no `slangc` on the build machine).
- Validated on Windows x64 and cross-compiled for Android ARM64; Linux/macOS not run here.

See the [issue tracker](https://github.com/MrMybal/CyTexyr/issues) for reports.
These are known limitations rather than a complete bug inventory.
