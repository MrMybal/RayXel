<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual · English</a><br>
      <a href="https://github.com/MrMybal/CyTexyr">Repository</a><br>
      <a href="https://github.com/MrMybal/CyTexyr/issues">Issues</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>Texture processing &amp; streaming</strong><br>
      <sub>C++20 · Cyngine · .cytex 1.0</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.1.2</strong></a><br>Source distribution</p>
      <p><sub>Windows x64<br>Android ARM64 cross-build</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyTexyr</h1>

Standalone C++20 texture library of the Cyngine ecosystem (MIT): image I/O, strict color
management, professional mipmaps, deterministic GPU block compression, the `.cytex` streaming
container, mip streaming and Sparse Virtual Texturing. No GPU API dependency (no Vulkan, DX12,
Metal or GL headers): CyTexyr produces and consumes upload-ready bytes. It serves engine
developers, asset tools, material editors and image viewers. The host renderer creates
GPU resources, uploads data and renders feedback.

> **0.1.2 · Source distribution**
>
> The `.cytex` format is version 1.0. Read the [version notes and limitations](VERSION.md)
> and report reproducible problems in the [issue tracker](https://github.com/MrMybal/CyTexyr/issues).
> Linux x64 is validated (Clang 23.1.7); macOS presets are provided, and macOS builds
> and ARM64 execution still need target validation.

The [English and French manual](Documentation/Documentation.html#/en/overview) includes
guides, troubleshooting and public API contracts. After cloning or downloading the repository,
open `Documentation/Documentation.html` directly in a browser. Keep its complete folder
together; reading needs neither a server nor Node.js. GitHub's file viewer does not run HTML.

[Version française](README.fr.md) · [Architecture](docs/Architecture.md) ·
[Binary format](docs/BinaryFormat.md) · [Color & mipmaps](docs/ColorAndMipmaps.md) ·
[Block compression](docs/BlockCompression.md) · [SVT](docs/VirtualTexturingSvt.md) ·
[Validation](docs/Validation.md) · [Consumer handoff](docs/ConsumerHandoff.md) ·
[Licensing](docs/Licensing.md)

## Features

* **Read / write**: PNG, JPG, TGA, BMP, Radiance HDR, OpenEXR (half / float), DDS (DX10 + legacy),
  KTX2 (DFD + key/values), `.cytex`; 2D, cubemaps, 2D / cube arrays, 3D volumes, full mip chains.
* **Color**: sRGB, linear Rec.709, ACEScg, Rec.2020, Display P3 (Bradford-adapted matrices),
  SIMD transfer functions (scalar / SSE2 / AVX2 / AVX-512 / NEON / SVE, runtime dispatch,
  bit-identical to scalar), channel packing (ORM), swizzle, premultiplied alpha,
  equirectangular HDRI <-> cubemap.
* **Mipmaps in linear light**: Box, Triangle, Kaiser, Lanczos3 (any size), normal-map
  renormalization, **Toksvig roughness anti-aliasing**, **alpha-test coverage preservation**,
  cubemap seam fix, 3D and array mips.
* **GPU encoding** (multi-threaded, `1 thread == N threads` bit for bit): BC1, BC3, BC4, BC5,
  BC6H (own encoder, UF16 / SF16), BC7, ASTC 4x4..8x8 LDR / HDR (opt-in).
* **`.cytex`**: 64-byte header (`CYTEXYR\x01`), contiguous always-resident MipTail, 4 KiB aligned
  range-readable mips, SVT tiles 128 / 256 + 4 / 8 texel borders, XXH64 content hash,
  `ITileCompressor` slot for `CyFold::Texture`.
* **Runtime**: `CytexReader`, `Ktx2DdsReader`, `MipStreamer` (budgeted residency), `SvtPageTable`
  (GPU feedback, LRU physical cache, page table) and `CyTexyrShared.slang` for Cyveyl.

---

## Installation and source build

Requires CMake 3.24+ and a C++20 compiler. Windows presets use Visual Studio 2022
with the C++ workload; portable presets use Ninja with GCC/Clang. Python 3 runs
the optional helper scripts.

```sh
git clone https://github.com/MrMybal/CyTexyr.git
cd CyTexyr
cmake --preset windows-x64-tests        # or: portable-tests (Ninja, Linux/macOS)
cmake --build --preset windows-x64-tests
ctest --preset windows-x64-tests
cmake --install build/windows-x64-tests --config Release --prefix build/install
```

Options: `CYTEXYR_BUILD_TESTS`, `CYTEXYR_BUILD_CLI` (ON), `CYTEXYR_BUILD_EXAMPLES`,
`CYTEXYR_BUILD_MEASUREMENTS`, `CYTEXYR_ENABLE_SIMD` (ON), `CYTEXYR_ENABLE_AVX512` (ON),
`CYTEXYR_ENABLE_SVE` (ON), `CYTEXYR_ENABLE_ASTC` (OFF, Apache-2.0 astc-encoder),
`CYTEXYR_SANITIZE_ADDRESS` (OFF). Helpers: `scripts/build.py`, `scripts/validate.py`,
`scripts/verify_simd.py`, `scripts/build_android.py`. Image/encoder dependencies are vendored
in `third_party/` (SHA-256 pinned in `third_party/manifest.json`); the default build downloads nothing.

Optional profiling: configure with `-DCYTEXYR_TRACE=ON`, then run
`cytexyr_cli cook input.png output.cytex --trace capture.cytrace`. This reuses a common
CyInsightLib package/target or fetches its pinned revision from the private repository.
The application owns the session; only CyTexyr code is instrumented. OFF removes the runtime
dependency. See [profiling](Documentation/Documentation.html#/en/tracing).

For portable builds, install from `build/portable-tests`. CMake installs libraries, headers,
CLI, shaders, notices and the complete HTML manual when present. Detailed build instructions
are in the [manual](Documentation/Documentation.html#/en/installation).

## Use

Set `CMAKE_PREFIX_PATH` to the installation prefix. Link only Runtime in a game
that consumes cooked textures; use the full target in image-import and cooking tools.

```cmake
find_package(CyTexyr 0.1 CONFIG REQUIRED)
target_link_libraries(game PRIVATE CyTexyr::Runtime)     # read cooked textures only
target_link_libraries(tools PRIVATE CyTexyr::CyTexyr)    # + ImageIo + Cook
# Slang: -I ${CyTexyr_SHARED_HEADERS_DIR}, ${CyTexyr_SHADERS_DIR}/cytexyr/CyTexyrShared.slang
```

```cpp
#include <cytexyr/CyTexyr.h>

cytexyr::Status cookAlbedo() {
    cytexyr::Image source;
    CYTEXYR_RETURN_IF_ERROR(cytexyr::loadImage("rock_albedo.png", source));
    cytexyr::TexCookSettings settings; // PC: BC7 sRGB, Kaiser mips
    std::vector<std::uint8_t> bytes;
    CYTEXYR_RETURN_IF_ERROR(cytexyr::cookToCytex(source, settings, bytes));
    return cytexyr::writeFileBytes("rock_albedo.cytex", bytes);
}
```

```sh
cytexyr_cli cook rock_normal.png rock_normal.cytex --usage normal        # BC5
cytexyr_cli hdri-to-cubemap sky.exr sky.cytex --size 512                 # BC6H cubemap
cytexyr_cli cook terrain.png terrain.cytex --svt 128 --svt-border 4       # SVT tiles
cytexyr_cli inspect terrain.cytex
```

## Status

Version 0.1.2 (`.cytex` 1.0). Validated on Windows x64 (MSVC 19.44, Release and Debug, scalar and
SIMD builds, AVX-512 host; Clang 23.1.7 `clang-cl`, warnings as errors), on Linux x64 (Ubuntu 24.04
under WSL, Clang 23.1.7) and cross-compiled for Android ARM64 (NDK 27 clang, NEON + SVE). macOS
builds use the `portable*` presets but were not run on this machine. See
[docs/Validation.md](docs/Validation.md).

---

## License

CyTexyr uses the [MIT License](LICENSE), Copyright (c) 2026 MrMybal CyberAlien.
Keep the full [third-party notices](third_party/licenses/) when redistributing included
components. Runtime links none of the vendored C++ components. This table is an index,
not a replacement for the complete license texts.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [stb](https://github.com/nothings/stb) | [MIT or public domain](third_party/licenses/stb.LICENSE.txt) | ImageIo: image codecs |
| [tinyexr](https://github.com/syoyo/tinyexr) | [BSD-3-Clause + OpenEXR notice](third_party/licenses/tinyexr.LICENSE.txt) | ImageIo: EXR |
| [miniz](https://github.com/richgel999/miniz) | [MIT](third_party/licenses/miniz.LICENSE.txt) | ImageIo: deflate |
| [bc7enc_rdo](https://github.com/richgel999/bc7enc_rdo) | [MIT or Unlicense](third_party/licenses/bc7enc_rdo.LICENSE.txt) for vendored files | Cook: BC1/3/4/5/7 |
| [bcdec](https://github.com/iOrange/bcdec) | [MIT or Unlicense](third_party/licenses/bcdec.LICENSE.txt) | Cook: block decoding |
| [astc-encoder](https://github.com/ARM-software/astc-encoder) | [Apache-2.0](third_party/licenses/astcenc.LICENSE.txt) | Cook: optional ASTC |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.LICENSE.txt) | HTML manual; generator is a documentation build tool |
| [CyInsightLib 0.1.1](https://github.com/MrMybal/CyInsightLib) (private) | [MIT](Documentation/DocData/assets/licenses/CyInsightLib.LICENSE.txt) | Optional shared profiling runtime, only with `CYTEXYR_TRACE=ON` |

## References

- [Manual · English](Documentation/Documentation.html#/en/overview) · [Français](Documentation/Documentation.html#/fr/overview)
- [Version notes](VERSION.md) · [Licensing](docs/Licensing.md)
- [Repository](https://github.com/MrMybal/CyTexyr) · [Issues](https://github.com/MrMybal/CyTexyr/issues)
- [Documentation sources and CyDoc 0.2.0 toolchain](.CyDocBuild/README.md)
