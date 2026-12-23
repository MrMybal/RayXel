# CySkalyr — Version history

The version is defined once in `include/cyskalyr/core/Version.h`
(`CYSKALYR_VERSION_MAJOR/MINOR/PATCH`) and read by `CMakeLists.txt`. The installed package uses
`SameMajorVersion` compatibility. While the major version is 0, every minor release may change
the ABI (the shared library's SOVERSION is `MAJOR.MINOR`). A change in the bits of any result is
a breaking change.

## Unreleased — corrections of the audit of 2026-12-22

**Results change** in the functions listed here, so the next version is 0.13.0. No signature
changes; `SweepHit` gains two fields (B2); `transformedBounds` (B8) and `clampFinite` are new.
Nothing to rebuild on disk: no file format is involved.

- **B1. Rays and sweeps against round shapes, from far away.** `intersect(Ray, Sphere)`,
  `intersect(Ray, Capsule)` and every sweep of a sphere or a capsule decided on `b * b - c`, the
  difference of two squared distances to the origin of the ray. In f32 its rounding error exceeds
  the squared radius: from 500 m, 35 % of the rays aimed at a sphere of 10 cm missed it. They now
  use the distance between the line and the centre (or the axis): no target missed and no false
  hit up to 1 km, the distance within 0.1 cm. Near the origin the results move by a few ulps
  (f32) and are 10 to 20 times closer to the reference; an origin inside the sphere keeps its bits.
  `intersect(Ray, Capsule)` costs 1 to 7 ns more; the sweeps stay within 15 % of their cost, all the
  changes of this version included.
- **B2. Sweeps of shapes already in contact.** Any contact at the start was a hit at time 0, even
  for a motion that leaves the obstacle: a capsule or a box resting on the ground could neither
  walk nor jump. Such a motion, or one along the surface, no longer hits; one that goes in still
  does, at time 0. Without motion a sweep remains an overlap test. `SweepHit` / `DSweepHit` gain
  `startedInContact` and `depth` at their end (a `SweepHit` goes from 32 to 40 bytes): a caller that
  relied on the hit at time 0 to push shapes apart now reads the depth, and calls `overlaps` or a
  sweep without motion to know about an overlap it is leaving. Boxes in contact from the start get
  the normal of the nearest way out instead of the opposite of the motion.
- **B3. `relativeTo(Transform, Transform)`** was `inverse(parent) * world`: a wrong translation for
  a parent with a non-uniform scale (off by as much as the parent is far), and in f32 the rounding of
  two large numbers for a parent far from the origin (0.08 cm at 1 km). It now finds the local
  transform for any non-zero parent scale, within 1e-4 cm of the exact answer at 1 km. The scale and
  the translation may move by a few ulps elsewhere; the rotation keeps its bits.
- **B4. `slerp(DQuat)` on small angles.** Below a quaternion angle of 0.03 it took the straight line
  that suits f32: off by 1e-6 radian for two rotations 0.063 radian apart, 6 m at the surface of a
  planet. It now does so only where the difference is below the f64 rounding. `slerp(Quat)` keeps its
  bits.
- **B5. `toRotator` at the half turns and near the poles.** The yaw and the roll of a half turn could
  be -180, outside the documented (-180, 180]: they are 180. Within 0.08 degree of a pole the pitch
  was snapped to +-90, turning the rotation by as much; it is now exact to the rounding of the
  angles, up to 6e-6 degree of a pole (6e-5 for an f32 quaternion). The angles of an f32 quaternion
  no longer depend on the rounding of its length. All results may move by a few ulps.
- **B6. `Quat::fromTo` for nearly opposite vectors.** Within 0.004 radian of the opposite (f32) it
  returned an arbitrary half turn, and up to 0.02 radian it used a cosine without digits: the turned
  vector missed its target by up to 0.23 degree. It is now exact to rounding everywhere. The results
  change only below a cosine of -0.9.
- **B7. `localInSector` stays below the size of the sector.** The rounding to f32 could give the size
  itself (65536 for x = 65535.999 or -1e-6), one cell too far for an index: the result is now the
  largest f32 below the size, for any sector size, when the sector is the one that contains the
  point. From another sector nothing changes.
- **B8. Bounds that contain what they bound.** New `transformedBounds(transform, Aabb)` (`Mat3x4`,
  `Mat4`, `Transform`, `RigidTransform`): the box of `transformed`, grown so that it contains every
  transformed point. `transformed` keeps its bits; its documentation now says that a point on the
  border may be a few ulps outside. `Sphere::fromAabb` contains the corners of the box by the test
  of `contains()`: its radius grows by a few ulps where one was outside.
- **B9. `closestPoint(Triangle, point)` on a flat triangle.** With aligned vertices the choice between
  the edges and the face was rounding noise: up to 74 cm off for a triangle of 1 m. Such a triangle
  (an angle under 0.16 degree at `a`, in f32) now gets the best of its edges and of its face, and one
  whose vertices `a` and `b` are the same point no longer gives NaN. The others keep their results.
- **B11. `closestPoints(Segment, Segment)` on nearly parallel segments** gave points too far apart, by
  up to 5e-4 of their length in f32 (0.05 cm for 1 m, 5 cm for 100 m), and for angles up to a few
  degrees. The error is now that of rounding (1e-7 of the length) at any angle. Capsules against
  capsules, `closestPoints(Segment, Triangle / Aabb)` and the sweeps use it: they may move by a few
  ulps. It costs 2 to 7 ns more.
- **B10. `inCone` for narrow cones.** In f32 the directions fell on a few rings (none but the axis for
  a half angle of 0.01 degree, 27 for 0.1 degree): they now fill the cone, with the same number of
  random draws. All its results move by a few ulps, more for the narrow cones.
- **B12. Two extreme inputs.** `intersect(Ray, Aabb / Obb)` and `intersect(Segment, Aabb)` gave a hit
  with NaN for a direction component below 3e-39 (f32) and an origin on a face: such a ray is
  parallel to the face, as for `RaySlabs`. `decompose` lost the mirror of a matrix whose scales
  multiply to less than 1e-45, or more than 3e38 (f32), within the magnitudes it accepts. Every other
  result keeps its bits. `raySlabs` accepts such a direction in a constant expression too.
- **A1. Sweeps that start in contact with a flat face went through it** (found by the new tests, not
  in the audit). When rounding left the shape a hair outside by its distance and a hair inside by
  the plane of the face, the entry got a tiny negative time and was dropped: 5 % of the spheres
  pushed again into a triangle they already touched fell through, as did capsules against capsules,
  boxes and triangles. A face thickened by the radius is now a volume a shape may start in. The
  results move by a few ulps, and the error on a triangle 1 km away goes from 0.1 to 0.02 cm.
  `closestPoint(Triangle, point)` above the face is now the projection along the normal: the
  direction to a triangle of 200 m no longer tilts by its rounding.
- **New: `clampFinite(value, low, high, fallback)`** (`core/Scalar.h`), for a value that comes from
  outside: NaN gives `fallback`, an infinity the nearer bound, also in a file compiled with fast
  math. `std::clamp` lets NaN through.

## 0.12.1 — dependency update

Patch release: no interface change, **no result changes**, same SOVERSION 0.12.

- Requires CySokl 0.4.0 (`find_package(CySokl 0.4.0)`, built with CySokl `13c1011`): its fixes
  (`String` assignment and `appendFormat`, `thisThread::sleepFor` on Windows, `fs::copyFile` onto
  itself, `parseNumber` under libc++ 20) and additions (`AddressWait`, `processAlloc`,
  `fs::sameFile`). CySkalyr uses none of the changed functions. `core/Config.h` and the build
  scripts reject an older CySokl.
- CySokl's shared library moved to SOVERSION 0.4: a shared CySkalyr 0.12.1 links
  `libcysokl.so.0.4` / the 0.4 `cysokl.dll` and goes with a shared CySokl 0.4.0. Optional tracing
  still pins CyInsightLib 0.1.1, as CySokl 0.4.0 does.
- The published packages (Windows, Linux and Android, static and shared) are rebuilt against
  CySokl 0.4.0. The 0.12.0 validation stands for the sources, which do not change.

## 0.12.0 — vectors that compute in registers, forms without a branch

Requires CySokl 0.3.1, as 0.11.1. **No result of 0.11 changes**: every existing function gives
the same bits (the regression digests are unchanged, and 29 rows over the public API were
compared with 0.11.1 under Clang 23, GCC 13, MSVC 19.40 and NDK Clang 18). The interface grows,
so the minor version moves and the shared library's SOVERSION is 0.12; it exports no new symbol
(the new types are in headers). A consumer that asks for `find_package(CySkalyr 0.6)` to `0.11`
accepts 0.12.0.

- `Vec3A` (`linear/Vec3A.h`): three f32 in one SIMD register, 16 bytes aligned on 16, with the
  functions of `Vec3` and the same bits. The type of the computation of a hot loop: a row of a
  contact solver takes 6.8 -> 4.5 ns (clang-cl), 8.9 -> 7.7 (MSVC), 8.5 -> 4.6 (GCC), 24.8 ->
  15.0 (Quest 3) when its data is stored as `Vec3A`.
- `Vec3Wide`, `Mat3Wide` (`linear/Vec3Wide.h`): four vectors, four 3 x 3 matrices side by side,
  each lane with the bits of the scalar function; `simd::transpose4`, `loadTransposed`,
  `storeTransposed`. Four independent rows at a time: x1.5 to x2.3.
- `overlaps` and `overlapsInterior` of f32 boxes have no branch: the same answers, a constant
  cost. Faster when the answer cannot be guessed or is yes (1.8 -> 0.7 ns against one query
  box), slower for pairs that almost never overlap (0.6 -> 1.0 to 1.4 ns). f64 boxes keep their
  code.
- Under Clang, a temporary `Vec3` stays in registers: `cross(a - b, c - d)` 1.66 -> 1.03 ns,
  chains of `rotate` and of `normalize(cross(...))` x1.3 to x1.4. GCC and MSVC keep their code
  and their times.
- ARM64: `cross` by components for 12-byte vectors (x3.2 on two arrays on a Quest 3), rotations
  of three lanes by one table lookup (`rotate(Quat, Vec3)` x1.9).
- Where the new types lose: `Vec3A` in a loop of one operation over arrays (compilers vectorise
  the `Vec3` loop across elements), and `Vec3A(v)` on 12-byte data just written under MSVC.
  Measurements and findings: [docs/Validation.md](docs/Validation.md), Jalon 22.

## 0.11.1 — dependency update

Patch release: no interface change, **no result changes**, same SOVERSION 0.11.

- Requires CySokl 0.3.1 (`find_package(CySokl 0.3.1)`, validated with CySokl `b9a4545`), which
  itself moved to CyInsightLib 0.1.1. `core/Config.h` and the build scripts reject an older
  CySokl, patch number included.
- Optional tracing pins CyInsightLib 0.1.1 (tag `v0.1.1`, commit `bc84472`: script functions,
  explicit scopes and coroutine tracks) and requires 0.1.1 from an installed package. CySkalyr's
  batch instrumentation uses it as is; default builds still have no dependency.
- `scripts/test_insight.py` passes against both, fetching CyInsightLib from GitHub: static-off
  (23 tests), static-on and shared-on (32 tests each), with the same result digest.

## 0.11.0 — functions over arrays, faster with the same bits, Cyngine's build conditions

Requires CySokl 0.3. **No result of 0.10.0 changes**: every exact function gives the same bits
(the regression digests are those of 0.10.0, and 29 groups of functions were compared with
0.10.0 on two million inputs each, with Clang 23, clang-cl 23 and GCC 13, for SSE2 and for
AVX2 + FMA). New: elementary functions over arrays (`batch/ArrayMath.h`), more
`cyskalyr::fast` variants. The shared library exports new symbols: its SOVERSION is 0.11. A
consumer that asks for `find_package(CySkalyr 0.6)` to `0.10` accepts 0.11.0.

- **Jalon 21: Cyngine's build conditions.** **No result
  changes** (the same bits as `2c30d13`, the revision Cyngine copied, on 29 groups of functions
  compiled with Clang 23, clang-cl 23 and GCC 13, for SSE2 and for AVX2 + FMA).
  - Requires CySokl 0.3 (`find_package(CySokl 0.3)`, validated with CySokl `2648905`, 0.3.0).
  - `CYSKALYR_TRACE_ENABLED` follows `CYINSIGHTLIB_ENABLED` when it is not defined
    (`core/Config.h`): Cyngine imports the sources without editing them.
  - `CYSKALYR_CYNGINE_STRICT` / `CYSKALYR_CYNGINE_TIER` reproduce Cyngine's compiler options and
    its four tiers (Debug, Development, Test, Shipping); `scripts/validate_cyngine.py` runs them
    with the engine's Clang 23.1.7 on Windows and in WSL; `docs/BuildManifest.md` lists what a
    foreign build system must know.
  - clang-cl no longer receives `/fp:precise` next to `/clang:-ffp-contract=off` (Clang 23 rejects
    the pair); the model is the same. `-Wno-c2y-extensions` when the compiler knows it.
  - `cyskalyr_kernel_symbols` also runs with an LLVM toolchain that has no `dumpbin`
    (`llvm-nm`, `llvm-objdump`), and checks only the symbols of LLVM bitcode objects (ThinLTO).
  - `sinCos(f32)` takes its two short kernels only where the target fuses (`CYSKALYR_SCALAR_FMA`):
    compiled for SSE2 alone, as Cyngine's modules are, they made it slower than the earlier
    algorithm (10.6 ns against 6.0 with Clang 23); now 6.0 there and 4.6 with AVX2 + FMA (5.6
    before Jalon 18). Same bits either way.
- **Jalon 20: the remaining gaps.**
  - Exact, **same bits as before**: `atan2(f32)` evaluates a degree-3 polynomial in t^2 (was 4)
    under a rounding test with a margin of 2^19 f64 ulps, and tests its domain once on the
    minimum and maximum of the bits (no difference from the earlier algorithm on 4 billion
    pairs). AVX-512 (Ryzen 9 7900X, clang-cl): 3.85 → 3.50 ns.
  - `cyskalyr::fast`: `fast::atan2(f32)` evaluates its own degree-2 polynomial in t^2 (within
    0.54 ulp of the true value): 3.73 → 2.82 ns. `fast::sin` and `fast::cos` apply the sign in the
    vector registers.
  - New fast variants with fused multiply-adds where the target has them: `fast::multiply(Quat,
    Quat)` (within 6 x 2^-24 of `a * b`), `fast::rotate(Quat, Vec3)` (12 x 2^-24 |v| of
    `rotate`), `fast::multiply(Mat4, Vec4)` (6 x 2^-24 of the sum of the terms). `fast::inverse`
    fuses its minors and cofactors: within 8 x 2^-24 k max|inverse| (k the condition number),
    still within 2 ulp of `inverse` where the target does not fuse; 6.11 → 5.55 ns.
  - `simd/ScalarFma.h`: `hardware::mulAdd` and `negMulAdd` on `Float4`.
- **Jalon 19: the last gaps behind other libraries.**
  - Exact, **same bits as before**: `atan2(f32)` first tries a short kernel (one division, a
    degree-4 polynomial) under the rounding test; `slerp(Quat)` computes its arc cosine with the
    short `acos` polynomial and its sines with the short kernel in lanes; `Mat3::fromQuat(f32)`
    computes in SIMD lanes with the same operations. The short kernels may use a fused
    multiply-add. Measured with AVX-512 (Ryzen 9 7900X, clang-cl, 1024 values): `atan2`
    5.2 → 3.85 ns, `slerp` 16.7 → 10.3, `quat.toMatrix` 1.37 (Jolt deterministic 1.43).
  - Arrays, `fast::sin`, `fast::cos`, `fast::sinCos`: a reduction by π/2 with one compensated
    rounding, the quadrant read from the rounding's bits, no select at the head of the dependency
    chain: 0.33 → 0.22 ns per value (AVX-512); within 1.15 ulp with a fused multiply-add, 1.39
    without (was 1.26 for both). `fast::exp` 0.18 → 0.14 ns; `fast::log` 0.29 → 0.20 (the
    significand reduced without a mask, the same results). Bounds unchanged (1.5 ulp, 2 for
    `log2` without FMA).
- **Jalon 18: faster with the same bits, and fast variants of the rotation operations.**
  - Exact functions, **same bits as before** (all regression digests unchanged): `exp`, `exp2`,
    `log`, `log2`, `pow`, `sin`, `cos`, `sinCos` of f32 first try a shorter f64 kernel and keep
    its result when its rounding to f32 is certain, else run the earlier algorithm (checked on
    all 2^32 arguments for the unary functions); `acos(f32)` evaluates one polynomial;
    `slerp(Quat)` computes its three sines in f64 SIMD lanes. Measured with AVX-512 (Ryzen 9
    7900X, clang-cl, 1024 values): `exp` 8.3 → 2.8 ns, `log` 10.2 → 2.6, `pow` 32.9 → 10.7,
    `exp2` 14 → 3, `log2` 10.4 → 2.8, `sin` 4.2 → 3.3, `acos` 6.7 → 4.2, `slerp` 32 → 17.
  - `cyskalyr::fast`: `sin`, `cos`, `sinCos`, `atan2` of f32 are now short polynomials (within
    0.61 ulp; the C library beyond |x| = 2^13 and for special values). New `fast::normalize`
    (`Vec3`, `Quat`; reciprocal square root estimate and one Newton step, 5 x 2^-23 relative),
    `fast::inverse(Mat4)` (2 ulp) and `fast::slerp(Quat)` (6 x 2^-24 of `slerp`; 6.4 ns).
  - Arrays (`batch/ArrayMath.h`): on the tiers with two f64 lanes (SSE2, SSE4.2, NEON), exact
    `exp`, `exp2`, `log`, `log2` call the scalar function, now faster than those kernels (same
    bits).
  - New internal headers `simd/SinLanes.h`, `simd/Estimate.h`, `simd/ScalarFma.h`.
- **Jalon 17: elementary functions over arrays** (`batch/ArrayMath.h`). `cyskalyr::sin`, `cos`,
  `sinCos`, `exp`, `exp2`, `log`, `log2` on an array of f32, dispatched like the other batch
  kernels:
  - exact (`cyskalyr::sin(in, out, count)`): each element gets the bits of the f32 function of
    `core/Math.h`, on every tier (the scalar algorithm evaluated in f64 lanes). Measured with
    AVX-512 (Ryzen 9 7900X, clang-cl): 1.2 to 1.8 ns per element, 3 to 8 times the loop over the
    scalar function; AVX2 2 to 5 times;
  - fast (`cyskalyr::fast::sin(in, out, count)`): f32 lanes, short polynomials, a fused
    multiply-add where the CPU has one; within a documented number of ulps, results may differ
    between tiers. 0.16 to 0.48 ns per element with AVX-512, comparable to Eigen;
  - elements outside a kernel's domain (NaN, infinities, large arguments) are computed by the
    scalar function; outputs may be the inputs. New test `cyskalyr_array_math_regression`, new
    measurement section `arrays`.
- Optional `CYSKALYR_TRACE` / `scripts/build.py --trace` integration with a single shared
  CyInsightLib 0.1.0 runtime. Batch entry scopes distinguish overloads and publish element counts;
  the application owns capture sessions. Disabled builds require no tracing SDK.
- Capture example, static/shared integration checks and bilingual tracing guide generated
  with CyDoc 0.2.0. Math APIs and numerical results remain unchanged.
- **Package fix: no FMA contraction for clang-cl consumers.** The no-contraction option was
  spelled for the compiler that configured CySkalyr (`${MSVC}` expanded into the exported
  target), so a clang-cl consumer of a package built by clang++, GCC or MSVC received
  `-ffp-contract=off`, which clang-cl ignores: under `/arch:AVX2` it fused `a * b + c` in the
  inline functions (`dot`, `cross`, `normalize`, `inverse`...), whose bits then differed from
  every other build. The installed `CySkalyrConfig.cmake` now spells the option for the
  consumer's compiler (`cmake/CySkalyrFpContract.cmake`, installed with it), and
  `scripts/validate.py` checks the consumer with every compiler of the host, built for AVX2 + FMA.
  Found by the comparison benchmark `benchmarks/versus`.

## 0.10.0 — world poses at their former cost, poses in a frame

Requires CySokl 0.2. What Cyphys measured when it put the rigid poses of 0.9.0 in its hot paths.
**Two results change**, both of functions introduced in 0.9.0: `transformed(WorldRigidTransform,
Aabb)` and `transformPoint(WorldRigidTransform, DVec3)`. Every other result of 0.9.0 is the same,
and so are the result digests. A consumer that asks for `find_package(CySkalyr 0.6)` to `0.9`
accepts 0.10.0.

- **Jalon 16**
  - `transformed(WorldRigidTransform, Aabb)` turns the box in f32 and places it in f64, as the
    code it replaced in Cyphys did, then grows it: 17 ns against 31 on x86-64, and 31 against 51
    to 59 on ARM64 (14 and 18 to 20 for the hand-written form, which does not contain every
    point).
    In 0.9.0 it brought the rotation back to unit length in f64 and worked in f64 throughout, at
    the cost of a square root and four divisions per body.
    The bounds still contain every transformed point, on the f32 path and on the f64 one; the
    growth is 2e-6 of the reach of the box, the reach being now the sum of its largest
    coordinates on the three axes.
  - `transformPoint(WorldRigidTransform, DVec3)` multiplies in f64 by the matrix of the f32
    rotation (built in f32, widened), as the code it replaced in Cyphys did: 5.6 ns against 7.5
    with MSVC, 3.7 with GCC. For a point of the body. For a point far from the centre,
    `transformPoint(pose.widened(), p)`.
  - **A pose as a frame**: `frame * local` and `relativeToFrame(world, frame)`, where the pose
    expressed in the frame keeps an f64 translation (a body in a moving grid, a bone under a root
    far from it). The frame is a `DRigidTransform` prepared once (`pose.widened()`), or a
    `WorldRigidTransform` prepared at each call. `relativeTo` gives an f32 pose and does not fit
    a pose that is far from the centre of the frame.
  - `widened()` is unchanged and still brings the rotation back to unit length in f64: this is
    what makes a frame an isometry. Going into a frame and back, 10 000 km from its centre, is
    off by 0.0001 cm through `widened()` and by 9 m through the f32 rotation as it is.
  - `normalizedOr(pose, fallback)` and `normalizedOr(pose, fallback, minLength)` for the three
    types: a rotation that has no direction (zero, NaN) gets the fallback instead of an assertion.
  - `Vec2` and `Vec3`: `+=`, `-=`, `*=` and `/=` are written component by component instead of
    `*this = *this + other`. Same operations, same values. With MSVC, a short loop on an
    accumulator stored the temporary and read it back at each turn: 7.0 ns against 6.05 for the
    sum of three points, which Cyphys saw as 6 % on its sweeps (`GjkConvex::center`).
  - The bounds of a transformed box (`transformed(matrix or transform, Aabb)`) are always
    inlined: called out of line, the box came back through memory and a caller that widened it
    waited for it on ARM64 (36 ns against 27).
  - `cyskalyr_measurements --only <section>` runs one section; a new section, `poses`.

## 0.9.0 — rigid transforms

Requires CySokl 0.2. What Cyphys found missing when it moved its public interface onto the shared
types: a pose without a scale, and the pose of a body whose position is an f64. **No result
changes**: nothing that existed is touched, every result of 0.8.0 is the same, and so are the
result digests. A consumer that asks for `find_package(CySkalyr 0.6)`, `0.7` or `0.8` accepts 0.9.0.

- **Jalon 15**
  - `RigidTransform` (f32, 32 bytes) and `DRigidTransform` (f64, 56 bytes), in
    `linear/RigidTransform.h`: a rotation and a translation, no scale. `transformPoint`,
    `transformDirection` and their inverses, `parent * local`, `inverse` (the true inverse: there
    is no scale to make it approximate), `relativeTo`, `normalized`, `lerp`, `toMat4`, `toMat3x4`,
    `toTransform`, and `rigidPart(Transform)` which drops the scale of a transform. In f32 every
    one of them gives the bits of the same operation on a `Transform` whose scale is one.
  - `WorldRigidTransform` (48 bytes), in `lwc/WorldRigidTransform.h`: the pose of a rigid body in
    a large world, position in f64 and rotation in f32. `transformPoint` (a local point in f32 or
    in f64), `inverseTransformPoint` (the position is subtracted in f64 first), `world * local`,
    `relativeTo(world, parent)`, `toCameraRelative` / `toWorld` (the pose relative to a camera or
    to a simulation island), `cameraRelativeMatrix`, `lerp` (the pose to draw between two steps),
    `widened()` and the constructor from a `DRigidTransform`.
  - `transformed(WorldRigidTransform, Aabb)`: world bounds in f64 that **contain** every
    transformed point of the box, whichever path computed it.
  - `transformed(RigidTransform, Aabb)`, `transformed(RigidTransform, Sphere)`,
    `Obb::fromAabb(box, RigidTransform)`, `transformToFrame` / `transformFromFrame` of a rigid
    transform (the pose of a headset or of a controller).
  - No product renormalises a rotation, as everywhere else in CySkalyr: the code that chains
    them calls `normalized()` where it chooses to.
  - `relativeTo` subtracts the two translations first. For two f32 poses one metre apart and
    10 km from the origin it is off by 3e-5 cm, where `inverse(parent) * world` is off by 0.4 cm.

## 0.8.0 — culling of bounds kept as records, faster bounds on ARM64

Requires CySokl 0.2. What Cyprism measured when it moved its meshlets onto the kernels.
**No result changes**: every result of 0.7.0 is the same, and so are the result digests. A
consumer that asks for `find_package(CySkalyr 0.6)` or `0.7` accepts 0.8.0.

- **Jalon 14**
  - `cullSpheres` and `cullSpheresAndCones` on **records**: bounds kept as an array of
    structures, four floats per sphere (centre, radius) and per cone (axis, cutoff), `stride`
    bytes apart (`ConstFloat4Records`, `recordsOf(const Sphere*)`, `recordsOf(const NormalCone*)`).
    The layout of a GPU buffer is culled as it is, without a copy into separate arrays: 0.8 to
    1.0 ns per cluster against 4.2 to 5.7 on AVX-512, 5.7 against 8.2 on NEON, for 65 536
    clusters of 32 bytes. The same visibility bits as the kernels on separate arrays. The cones of
    a block that is entirely outside the frustum are not read.
  - `visibilityToBytes` and `visibleIndices`: a visibility mask as one byte per element, or as
    the list of the visible ones (what a draw call consumes).
  - `boundsOfPoints`, `maxDistanceSquared` and `boundsOfPointRanges` on ARM64: 0.49 ns per point
    against 0.64, and 81 to 95 ns against 109 for the refit of a cluster of 64 points. The running
    bounds are kept by the one-instruction minimum of NEON; a cloud that holds a NaN, or
    infinities of both signs, is noticed and walked again the former way. Same bits, on every
    input.

## 0.7.0 — rounding to an integer in one conversion

Requires CySokl 0.2. The first libraries to migrate measured what the rounding functions cost
when the caller wants an integer. **No result changes**: every result of 0.6.0 is the same, and
so are the result digests. A consumer that asks for `find_package(CySkalyr 0.6)` accepts 0.7.0.

- **Jalon 13**
  - `truncToI64`, `floorToI64`, `ceilToI64`, `roundToI64` (f32 and f64): the value of `trunc`,
    `floor`, `ceil` and `round` as an `i64`, without building the rounded floating-point value
    first. Defined for every input: they saturate at the ends of the `i64` range (infinities
    included) and give 0 for NaN, on every compiler and CPU. `roundToI64` is two to three times
    as fast as `static_cast<i64>(round(x))`, on x86-64 and on ARM64 (asked by Cyprism for its
    weld keys). On ARM64 they are one instruction each (`simd/ScalarRounding.h`).
  - `floorToInt`, `ceilToInt`, `roundToInt` convert once as well (same values, same requirement
    that the result fits an `i32`): two to three times as fast, and so are the normalised packing
    functions of `extra/Packing.h`, which call `roundToInt`.
  - `sectorOf` takes the same path: the same sector for every position and size, in a third of
    the time on x86-64 and a sixth on ARM64 (CyOrbe measured it slower than the code it replaced).
  - **Fixed**: the shared library on Linux has a run path (`$ORIGIN`, then the CySokl it was
    linked with). Before, a program that called CySkalyr without calling CySokl itself, linked by
    GCC with `--as-needed`, did not start (`libcysokl.so.0.2` not found). Reported by Cyprism.
  - Scripts: packages are installed and checked in `build/staging/`, and the official prefixes
    are replaced file by file once every step has passed, never emptied (`--no-publish`,
    `--publish-only`). They used to be removed first, under the builds of the other libraries.
  - Documentation: which side of a triangle is its front (`docs/Conventions.md`,
    `docs/ConsumerHandoff.md`), until now stated only in `geom/Triangle.h`.

## 0.6.0 — what the ten readiness reports asked for

Requires CySokl 0.2. The ten Cyngine libraries checked 0.5.0 against their own code before
migrating; this version adds what they still missed. **One result changes**: the numbers drawn
from `CounterRng` (see below). Every other result of 0.5.0 is unchanged, and the result digests
are the same.

- **Jalon 12**
  - `boundsOfPointRanges`: the box and the squared radius of many small clouds of points in one
    call (the refit of the clusters of a mesh). The same bits as `boundsOfPoints` followed by
    `maxDistanceSquared` for each range, without their two dispatched calls per range.
    `boundsOfPoints` itself reads the three coordinates in one pass (about 1.6 times faster).
  - `normalizeOr(v, fallback, minLength)` for `Quat`, `Vec2` and `Vec4` (`Vec3` had it).
  - `angularVelocityToFrame` / `angularVelocityFromFrame`: angular velocities and rotation
    vectors across coordinate systems (the axis is reversed when the handedness changes).
  - `stableOrthonormalBasis`: a tangent basis that does not flip on vertical walls, floors or
    ceilings (`orthonormalBasis` jumps across `normal.z == 0`).
  - `DRayHit`, `DRayInterval`, `DTriangleHit`: the f64 aliases of the ray results.
  - **Changed**: `CounterRng` has a fourth field, `subkey`, and draw `n` is now
    `pcgHash(seed, key, subkey, n)` (it was `pcgHash(seed, key, n, 0)`): the stream can be named
    by three values (emitter, particle, tick) and agrees with a shader that hashes the same four
    numbers. `CounterRng{seed, key}` still compiles and gives other numbers than in 0.5.0.
  - Fixed before release: the lower bounds of the boxes written by the new kernel kept a negative
    zero under MSVC, which drops `x + 0.0f` when it packs several stores together. Zero bounds
    are now normalised by a comparison (see docs/SimdAndDeterminism.md).

## 0.5.0 — fast elementary functions, as a choice

Requires CySokl 0.2. Additions only (headers): no result of a 0.4.0 function changed.

- **Jalon 11** — `core/FastMath.h`: namespace `cyskalyr::fast`, the elementary functions of the
  platform's C library (`sin`, `cos`, `sinCos`, `tan`, `tanh`, `asin`, `acos`, `atan`, `atan2`,
  `exp`, `exp2`, `log`, `log2`, `log10`, `log1p`, `pow`, `cbrt`), chosen call by call instead of
  the exact ones. Determinism stays the default; it is no longer the only option.

## 0.4.0 — what the ten migration audits asked for

Requires CySokl 0.2. Additions only: no result of a 0.3.0 function changed, and the result digests
of 0.3.0 are unchanged. The shared library becomes `libcyskalyr.so.0.4`.

- **Jalon 10** — `core/Math.h`: `exp2`, `log2`, `log10`, `log1p`, `tanh` (f32 and f64), `ldexp`
  and `frexp`; `geom/Aabb.h`: `containsHalfOpen`, `overlapsInterior`, `distanceSquared(box, box)`,
  `depthInside`; `geom/`: `overlaps(triangle, box)`, `intersect(segment, triangle)`,
  `intersect(segment, box)`, `raySlabs(segment)`; `linear/Quat.h`: `rotationVector` and
  `fromRotationVector`; `linear/Vec3.h`: `projectOnPlane`, `normalizeOr` with a minimum length;
  `linear/DualQuat.h`: `DualQuat`; `lwc/Sectors.h`: `SectorCoord` (64-bit) and its conversions;
  `extra/Packing.h`: normalised integers and octahedral unit vectors; `extra/Half.h`:
  `packHalf2x16`, `halfUlp`; `random/Sequences.h`: `pcgHash`, `CounterRng`, `halton`;
  `conventions/CoordinateSystems.h`: `kOpenXrFrame`; `batch/Kernels.h`: `translatePoints`.

## 0.3.0 — what the first Cyngine libraries asked for

Requires CySokl 0.2. Additions only, asked for by the physics engine (Cyphys) and the meshlet
library (Cyprism) when they moved to CySkalyr: no result of a 0.2.0 function changed, and the
result digests of 0.2.0 are unchanged. The shared library becomes `libcyskalyr.so.0.3`.

- **Jalon 8** — `geom/Ray.h`: `RaySlabs`, a ray prepared for many box tests, and `raySlabs()`;
  `geom/Intersections.h`: `intersect(RaySlabs, Aabb, maxDistance)`, without a division;
  `batch/Kernels.h`: `ConstBoundsSoa` (boxes by their corners), `intersectAabbs` (one ray against
  many boxes: hit mask and entry distances) and `overlapAabbs` (one box against many), inline up
  to 64 boxes for the nodes of a hierarchy and dispatched to the SSE2 / AVX2 / AVX-512 / NEON
  kernels beyond; `linear/Quat.h`: `swingTwist` and `integrateRotation`; `linear/Vec3.h`:
  `orthonormalBasis`.
- **Jalon 9** — `core/Math.h`: `cbrt` (f32 and f64, correctly rounded, any sign);
  `geom/NormalCone.h`: `NormalCone` and `facesAway` (back-face test of a cluster of triangles);
  `batch/Kernels.h`: `ConstConeSoa`, `cullSpheresAndCones` (frustum and cone of normals in one
  pass, exact or fused), `boundsOfPoints` (box of a cloud of points, NaN skipped) and
  `maxDistanceSquared` (squared radius about a centre).

## 0.2.0 — engine tools and fused arithmetic

Requires CySokl 0.2. Additions only: no result of a 0.1.0 function changed, and the result digests
of 0.1.0 are unchanged. The minor version moves because the exported kernel functions gained an
argument, which breaks binary compatibility: code built against 0.1.0 must be recompiled. The
shared library becomes `libcyskalyr.so.0.2`.

- **Jalon 7** — `conventions/Screen.h` (`Viewport`, pixels to and from normalised device
  coordinates, `worldToScreen`, `screenToWorld`, `screenRay`) and `toWorld(Ray, origin)`;
  `linear/Decomposition.h` (`decompose`, `tryDecompose`); `geom/Sweeps.h` (moving sphere or capsule
  against plane, sphere, capsule, box and triangle; moving box against box), with
  `closestPoints(segment, triangle | box)`, `overlaps(capsule | sphere, triangle)`,
  `overlaps(capsule, box)` and `intersect(ray, capsule)`; `KernelArithmetic::Fused`, an optional
  last argument of the batch kernels that multiply, and `fusedKernelsAvailable()`.

## 0.1.0 — first version

Requires CySokl 0.2.

- **Jalon 0** — CMake package (`CySkalyr::CySkalyr`, static or shared), build and validation
  scripts, test harness; `core/`: `Config.h`, `Version.h`, `Errors.h` (codes from 0x8100),
  `Constants.h`, `Scalar.h`, `Approx.h`, `Angle.h`, `Math.h` (deterministic, constexpr `sqrt`,
  `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `atan2`, `exp`, `log`, `pow`).
- **Jalon 1** — `simd/`: `Float4`, `Mask4` on SSE2, NEON or a scalar fallback; `linear/`: `Vec2`,
  `Vec3`, `Vec4` and their integer and f64 forms.
- **Jalon 2** — `Quat`, `Mat3`, `Mat4`, `Mat3x4`, `Transform`, `Rotator`; `conventions/`: view
  matrices, reversed-depth projections, conversions to other coordinate frames.
- **Jalon 3** — `geom/`: `Aabb`, `Sphere`, `Plane`, `Ray`, `Segment`, `Triangle`, `Capsule`, `Obb`,
  `Frustum`, ray casts and closest points; `lwc/`: world f64 to camera f32, conservative bounds,
  floating origin.
- **Jalon 4** — `batch/`: array kernels (point and vector transforms, clip-space positions, `Mat4`
  and `Mat3x4` products, camera-relative positions, box and sphere frustum culling) built per
  instruction set (scalar, SSE2, SSE4.2, AVX2, AVX-512, NEON) and dispatched at run time from
  `cysokl::activeCpuBackend()`; bit-identical on every tier.
- **Jalon 5** — `random/Distributions.h` (scalars, directions, rotations, points in shapes,
  shuffle, weighted choice); `extra/`: `Color` / `Color8` / `Hsv`, `Half` and `HalfVec2/3/4`,
  easing functions and Bezier / Hermite / Catmull-Rom splines.
- **Jalon 6** — measurement program, examples, Android build script, documentation.
