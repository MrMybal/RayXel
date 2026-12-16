<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/en/overview">Local HTML manual</a><br>
      <a href="https://github.com/MrMybal/CySkalyr">Repository</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CySkalyr</strong>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Library license</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.12.0</strong></a><br><strong>SOURCE DISTRIBUTION</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CySkalyr</h1>

A C++20 SIMD 3D/4D mathematics library for engine developers in the **Cyngine** ecosystem.
Built on [CySokl](https://github.com/MrMybal/CySokl), it supplies the shared types, conversions
and reproducible calculations used across engine modules.

> **0.12.0 · Source distribution**
>
> This version adds vectors that compute in SIMD registers (`Vec3A`, `Vec3Wide`, `Mat3Wide`).
> No result of 0.11 changes: read the [version history](VERSION.md) before updating. The
> project does not declare an Alpha, Beta or Stable maturity stage.

## Using CySkalyr

Keep world positions in f64, render in camera-relative f32, and share the same conventions
across systems. Exact calculations are reproducible; faster alternatives are explicit choices
at the call site.

```cpp
#include <cyskalyr/CySkalyr.h>

int main() {
    using namespace cyskalyr;
    static_assert(cross(Vec3::forward(), Vec3::right()) == Vec3::up());
    const Quat yaw = toQuat(Rotator::fromDegrees(0.0f, 90.0f, 0.0f));
    const Vec3 direction = rotate(yaw, Vec3::forward());
    return nearlyEqual(direction, Vec3::right(), 1.0e-6f, 0.0f) ? 0 : 1;
}
```

A positive yaw turns forward toward the right. The [English manual](Documentation/Documentation.html#/en/overview)
covers integration, poses, geometry, SIMD arrays and large worlds.

## Features

- **One convention:** left-handed, Z up, +X forward, +Y right, one unit = one centimetre;
  column vectors and reversed depth.
- **Exact by default:** matching scalar/SIMD bits under strict floating-point rules; NaN sign
  and payload excluded. `fast::` and FMA remain explicit.
- **Two SIMD stages:** inline SSE2/NEON types and run-time array dispatch on SSE2, SSE4.2,
  AVX2, AVX-512 or NEON.
- **Small integration surface:** no allocation, exceptions or RTTI in normal math builds;
  CySokl is the only required C++ library dependency. CyInsightLib tracing is optional.

| Module | Content |
|---|---|
| `core/` | scalars, angles, comparisons in ulps, deterministic `sin` `cos` `tan` `asin` `acos` `atan` `atan2` `exp` `exp2` `log` `log2` `log10` `log1p` `pow` `sqrt` `cbrt` `tanh`, exact `ldexp` / `frexp`; `cyskalyr::fast::` for the platform's faster, unspecified versions |
| `simd/` | `Float4`, `Mask4`: SSE2, NEON or scalar, same results |
| `linear/` | `Vec2/3/4`, `IVec2/3/4`, `Quat`, `Mat3`, `Mat4`, `Mat3x4`, `Transform`, `RigidTransform` (no scale), `Rotator` and their f64 twins; matrix decomposition, swing-twist, rotation vectors, integration of an angular velocity, dual quaternions |
| `conventions/` | view matrices, reversed-depth projections, pixels and picking rays, conversions to glTF / Unity / Blender / Unreal frames |
| `geom/` | `Aabb`, `Sphere`, `Plane`, `Ray`, `Segment`, `Triangle`, `Capsule`, `Obb`, `Frustum`, ray casts (also with a ray prepared for many boxes), closest points, swept sphere / capsule / box, cone of normals of a meshlet |
| `lwc/` | world f64 to camera f32, conservative bounds, floating origin, 64-bit sector coordinates, `WorldRigidTransform` (the pose of a rigid body: f64 position, f32 rotation) |
| `batch/` | array kernels (transforms, matrix products, camera-relative positions, frustum culling with or without a cone of normals, bounds of a cloud of points, one ray or one box against many boxes) with run-time dispatch; fused multiply-add on request, per call; `sin` `cos` `sinCos` `exp` `exp2` `log` `log2` over arrays of f32, exact (the bits of the scalar functions) or `fast::` (a few ulps) |
| `random/` | uniform, normal, exponential, directions, rotations, points in shapes, shuffle, weighted choice; stateless counter hash (the same in a shader), Halton |
| `extra/` | `Color` / `Color8` (exact sRGB), `Half` floats, easing functions and splines |

---

## Installation

This distribution provides source code. Build the library and link its installed CMake target.
The project's existing validation covers Windows x64 (MSVC, clang-cl), Linux x64 (GCC, Clang)
and one Android ARM64 device. macOS has never been built; Windows ARM64 has only had syntax checks.

After obtaining the repository, open `Documentation/Documentation.html` in a browser. Keep the
entire `Documentation/` folder together: reading requires neither a server nor Node.js. GitHub
displays the HTML as source; open the reader from your local checkout.

## Source, build and required libraries

Requirements: a **C++20** compiler, **CMake 3.24+**, **Python 3.10+** for helper scripts and
[CySokl 0.3.1+](https://github.com/MrMybal/CySokl). Ninja is used when available.

```sh
git clone https://github.com/MrMybal/CySokl.git
git clone https://github.com/MrMybal/CySkalyr.git
cd CySkalyr
python scripts/build.py --install-prefix build/install
```

The script finds the sibling CySokl package or builds a matching variant inside CySkalyr's
`build/deps/`. It builds Release and runs tests before installation. Use `--cysokl-prefix`
for an existing CySokl package.

In your application, add both installed prefixes to `CMAKE_PREFIX_PATH`, then:

```cmake
find_package(CySkalyr 0.12 CONFIG REQUIRED)
target_link_libraries(app PRIVATE CySkalyr::CySkalyr)
```

<details>
<summary>Build variants and options</summary>

```sh
python scripts/build.py --shared --install-prefix build/install-shared
python scripts/build.py --config Debug
python scripts/validate.py --wsl --no-publish
python scripts/build_android.py --run-tests
```

Shared builds require shared CySokl. WSL validation needs Linux compilers; Android tests need
the NDK and a connected device. CMake options: `CYSKALYR_BUILD_TESTS`, `CYSKALYR_BUILD_EXAMPLES`,
`CYSKALYR_BUILD_MEASUREMENTS`, `CYSKALYR_BUILD_SHARED`, `CYSKALYR_SANITIZE_ADDRESS`,
`CYSKALYR_SANITIZE_THREAD`, `CYSKALYR_WARNINGS_AS_ERRORS`, `CYSKALYR_SIMD_FORCE_SCALAR`,
`CYSKALYR_PROPAGATE_FP_CONTRACT`, `CYSKALYR_INSTALL`, `CYSKALYR_TRACE`, `CYSKALYR_TRACE_FETCH`.

Keep the strict floating-point options propagated by the target; avoid fast-math and implicit
multiply-add contraction for reproducible results.

</details>

---

## Debug with CyInsightLib

```sh
python scripts/build.py --trace --build-dir build/trace --install-prefix build/install-trace
```

Tracing defaults to OFF. ON reuses a common shared CyInsightLib runtime, finds an installed
0.1.1 package or fetches the pinned integration revision. Use
`--cyinsight-prefix <prefix> --no-trace-fetch` for an installed offline SDK, or
`--cyinsight-source <checkout>` for local sources. The application owns the session;
CySkalyr emits batch scopes and element counts. Run `cyskalyr_example_CyInsightCapture`
from the build directory (add `.exe` on Windows) for a capture.
See the [tracing guide](.CyDocBuild/manual/en/tracing.md) or the
[local manual](Documentation/Documentation.html#/en/tracing) for runtime sharing, deployment and CLI/MCP reading.

## License

**CySkalyr uses the [MIT license](LICENSE).** Copyright (c) 2026 MrMybal CyberAlien.

| Library · source | License · terms | Use / scope |
| --- | --- | --- |
| [CySokl 0.3.1+](https://github.com/MrMybal/CySokl) | [MIT](Documentation/DocData/assets/notices/CySokl-MIT.txt) | Required first-party C++ foundation; installed separately. |
| [CyInsightLib 0.1.1](https://github.com/MrMybal/CyInsightLib) | [MIT](Documentation/DocData/assets/notices/CyInsightLib-MIT.txt) | Optional shared runtime when `CYSKALYR_TRACE=ON`. |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/notices/CyDoc-MIT.txt) | Manual reader and generation; independent of the C++ runtime. |
| [marked](https://github.com/markedjs/marked) | [MIT](Documentation/DocData/assets/notices/marked-LICENSE.md) | Build-time Markdown compilation only. |
| [PrismJS](https://github.com/PrismJS/prism) | [MIT](Documentation/DocData/assets/notices/prismjs-LICENSE) | Build-time code highlighting only. |
| [esbuild](https://github.com/evanw/esbuild) | [MIT](Documentation/DocData/assets/notices/esbuild-LICENSE.md) | Build-time reader bundling only. |

No optional media reader is enabled. Retain the complete notices; this table indexes the
components and does not replace their license texts.

## References and links

- [English manual to open locally](Documentation/Documentation.html#/en/overview)
- [Version history](VERSION.md)
- [C++ examples](examples/)
- [Repository](https://github.com/MrMybal/CySkalyr) · [Issue tracker](https://github.com/MrMybal/CySkalyr/issues)
- [Technical architecture](docs/Architecture.md) · [Integration contract](docs/ConsumerHandoff.md)

<details>
<summary><strong>AI Usage</strong></summary>

- [Primary guide and manual index](Documentation/DocAI.md)
- [Build and integrate the library](.CyDocBuild/manual/en/quickstart.md)
- [Public API map](.CyDocBuild/manual/en/api.md)
- [Manual sources and generation](.CyDocBuild/README.md)

</details>
