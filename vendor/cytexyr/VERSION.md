# CyTexyr Version History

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
