<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Manual</a><br>
      <a href="https://github.com/MrMybal/CySokl">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CySokl</strong><br><sub>C++20 foundation library</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.3.1</strong></a><br><sub>Source distribution</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CySokl</h1>

**CySokl** is the C++20 foundation library of the **Cyngine** ecosystem. It supplies
portable types, CPU/SIMD detection, containers, identifiers, allocators and diagnostics
for games, plugins and tools. It has **zero mandatory third-party C++ dependencies**, builds
as a static library by default, and supports shared linkage for process-wide state.

> **0.3.0** adds growable strings, text parsing, paths and files, threads, mutexes and
> clocks. Rebuild consumers when changing a 0.x minor version. Read the
> [version notes and compatibility limits](VERSION.md).

## Use CySokl

Include `<cysokl/CySokl.h>` or just the headers your module needs. Link the exported
`CySokl::CySokl` target from CySkalyr, Cyngine Core or a standalone project.

| Area | Components |
| --- | --- |
| Platform | OS, architecture and compiler macros; byte order; runtime CPU and OS SIMD detection |
| Types | Fixed-width primitives, flags, `Version`, `Status`, `Result<T>`, handles, UUIDs, callbacks, `TypeId` |
| Hashing | XXH64 and FNV-1a, streaming and constexpr hashing, `Hasher`, four-byte interned `Name` |
| Containers | `Vector`, `SmallVector`, `FixedVector`, `HashMap`, `HashSet`, `SlotMap`, ring buffers, bitsets, `Span` |
| Memory | Allocator interface and policies, aligned storage, allocation hooks, intrusive reference counting, scope guards |
| Text | Fixed and growable strings, UTF transcoding, number and boolean parsing, ASCII helpers |
| System | Paths, files and directories, atomic file replacement, `Mutex`, `ConditionVariable`, `Thread`, clocks |
| Utilities | Checked arithmetic, deterministic PRNGs, `SpinLock`, assertion handler |

```cpp
#include <cysokl/CySokl.h>
#include <cstdio>

int main() {
    cysokl::SmallVector<cysokl::Name, 8> names;
    names.emplace_back("Spine_01");
    const auto id = cysokl::Uuid::generateV5(
        cysokl::Uuid::kNamespaceUrl, "/Game/Rock");
    std::printf("%zu %s %s\n", names.size(),
        cysokl::toString(cysokl::activeCpuBackend()), id.toString().c_str());
}
```

Use a single shared CySokl library when names, allocation hooks and diagnostics cross
DLL/plugin boundaries. The [integration guide](docs/ConsumerHandoff.md) explains the contract.

---

## Installation

Build from source with CMake 3.24+, a C++20 compiler and a build tool such as Ninja.
Python 3 is optional for the helper scripts. Windows needs Visual Studio C++ tools;
Linux uses GCC or Clang. Presets also exist for AppleClang and Android NDK.
The recorded 0.3.1 validation covers Windows x64, Linux x64 and Android arm64 (executed on a
Meta Quest 3); macOS and Windows ARM64 execution remain unvalidated.

```sh
git clone https://github.com/MrMybal/CySokl.git
cd CySokl
python scripts/build.py --install-prefix build/install
```

The helper configures Release, builds the library and examples, runs tests and
installs the package. It finds the Visual Studio environment automatically on Windows.
The default C++ build downloads nothing.

From your consumer project:

```cmake
find_package(CySokl 0.3 CONFIG REQUIRED)
target_link_libraries(MyTarget PRIVATE CySokl::CySokl)
```

Set `CMAKE_PREFIX_PATH` to the absolute installation prefix. Open
[`Documentation/Documentation.html`](Documentation/Documentation.html#/en/overview)
from a local checkout or installed package for the searchable English/French manual.
Keep its adjacent `DocData/` directory; reading requires no server or Node.js.

## Source, build and required libraries

### Debugging and profiling

Enable the optional [CyInsightLib integration](Documentation/Documentation.html#/en/tracing)
to collect CySokl and application scopes in one application-owned session:

```sh
python scripts/build.py --compiler cl --config RelWithDebInfo --build-dir build/trace --trace
build/trace/cysokl_example_CyInsightCapture.exe
```

The example writes `cysokl.cytrace`. `CYSOKL_TRACE=OFF` is the default and needs no SDK.
ON reuses the parent application's shared runtime or an installed package, otherwise
fetching the pinned public GitHub tag `v0.1.1`. Use `--cyinsight-source` for local sources
or `CYSOKL_TRACE_FETCH=OFF` with an installed package. On Linux, select `g++` and omit
`.exe`. The [guide](Documentation/Documentation.html#/en/tracing) covers DLL deployment,
logs, allocation request sizes, buffer growth and thread/session lifetimes.

<details>
<summary>Presets and build options</summary>

From a configured compiler environment:

```sh
cmake --preset windows-msvc-release
cmake --build --preset windows-msvc-release
ctest --preset windows-msvc-release
```

On Linux, use `linux-gcc-release`. Other presets are listed in
[CMakePresets.json](CMakePresets.json).

| Option | Default | Effect |
| --- | --- | --- |
| `CYSOKL_BUILD_TESTS` | OFF | Regression tests and public-header checks |
| `CYSOKL_BUILD_EXAMPLES` | OFF | Three runnable examples |
| `CYSOKL_BUILD_MEASUREMENTS` | OFF | Measurement executable |
| `CYSOKL_SANITIZE_ADDRESS` | OFF | ASan, plus UBSan on configured Clang/GCC toolchains |
| `CYSOKL_SANITIZE_THREAD` | OFF | TSan on supported Linux/macOS toolchains |
| `CYSOKL_WARNINGS_AS_ERRORS` | OFF | `/WX` or `-Werror` |
| `CYSOKL_BUILD_SHARED` | OFF | One state shared by executable and plugins |
| `CYSOKL_BUILD_TIER` | empty | `Shipping` disables ensure reports |
| `CYSOKL_TRACE` | OFF | Optional CyInsightLib scopes, metrics and diagnostic logs |
| `CYSOKL_TRACE_FETCH` | ON | Permit SDK retrieval only for an enabled trace build |

Presets enable tests, examples and warnings as errors. Use `add_subdirectory` and
the same exported target to embed a source checkout. The default C++ library requires
only the standard library, compiler intrinsics and the platform thread support
resolved by CMake. Documentation generation uses a separate pinned toolchain.

</details>

---

## License

**[MIT](LICENSE)** — Copyright © 2026 MrMybal CyberAlien.
The default CySokl build bundles no third-party C++ library. Its XXH64 implementation follows the
public specification rather than importing xxHash source.

The documentation has separate generation tools and reader notices:

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CyInsightLib 0.1.1](https://github.com/MrMybal/CyInsightLib) | [MIT](Documentation/DocData/licenses/CyInsightLib.txt) | Optional shared profiling runtime, enabled only by `CYSOKL_TRACE` |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) | [MIT](Documentation/DocData/licenses/CyDoc.txt) | HTML manual reader and generation; independent of the C++ runtime |
| [marked](https://github.com/markedjs/marked) | [MIT](Documentation/DocData/licenses/marked.txt) | Build-time Markdown compilation |
| [PrismJS](https://github.com/PrismJS/prism) | [MIT](Documentation/DocData/licenses/PrismJS.txt) | Build-time code highlighting |
| [esbuild](https://github.com/evanw/esbuild) | [MIT](Documentation/DocData/licenses/esbuild.txt) | Build-time reader bundling |

The table indexes the complete notices retained in `Documentation/DocData/licenses/`.

## References and links

- [English manual](Documentation/Documentation.html#/en/overview) · [Manuel français](Documentation/Documentation.html#/fr/overview)
- [Version notes](VERSION.md) · [Source repository](https://github.com/MrMybal/CySokl) · [Issue tracker](https://github.com/MrMybal/CySokl/issues)
- [Architecture](docs/Architecture.md) · [Conventions and macros](docs/ConventionsAndMacros.md)
- [Containers and memory](docs/ContainersAndMemory.md) · [Names, UUIDs and hashing](docs/NameUuidAndHashing.md) · [Foundation utilities](docs/FoundationUtilities.md)
- [Consumer integration](docs/ConsumerHandoff.md) · [Examples](examples)

<details>
<summary><strong>AI Usage</strong></summary>

- [Primary manual guide](Documentation/DocAI.md) — available pages, routes and reader contract.
- [Build and integrate CySokl](docs/ConsumerHandoff.md) — library consumers and module boundaries.

</details>
