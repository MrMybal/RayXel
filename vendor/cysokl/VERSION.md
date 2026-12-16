# CySokl — Version history

The version is defined once in `include/cysokl/types/Version.h` (`CYSOKL_VERSION_MAJOR/MINOR/PATCH`)
and read by `CMakeLists.txt`. The installed package uses `SameMajorVersion` compatibility.

[Français](VERSION.fr.md)

## Documentation and distribution

Optional CyInsightLib integration is available through `CYSOKL_TRACE` (OFF by
default). Instrumented builds share the application's runtime and report allocation
requests, container growth, name interning, UUID generation, initial CPU detection
and diagnostics. The example application owns the session and writes `.cytrace`.
The [tracing guide](Documentation/Documentation.html#/en/tracing) documents setup,
installed consumers and lifecycle rules. The default library remains dependency-free.

The 0.2.0 API is documented in the complete English/French
[local manual](Documentation/Documentation.html#/en/overview), generated with CyDoc 0.2.0.
CMake installs the complete manual, both READMEs and version histories. The C++ API
and library version remain unchanged by these documentation additions.

No Alpha/Beta/Stable maturity designation has been assigned in this project's notes.
For reproducible bugs, use the [issue tracker](https://github.com/MrMybal/CySokl/issues).
The documented limitations below are not a list of confirmed bug tickets.

### Compatibility and known limitations

- Name IDs and pointer-derived hashes are process-local. Persist names as text.
- Static copies in separate DLLs do not share global state; use one shared CySokl.
- Name case folding is ASCII-only; interned memory is append-only.
- Version 0.2 changes container template signatures and the shared SOVERSION to 0.2;
  version 0.3 adds exported symbols and moves the shared SOVERSION to 0.3.
- Windows x64 and Linux x64 have recorded 0.3.1 validation (MSVC, clang-cl, GCC, Clang 18 and
  the Cyngine Clang 23.1.7 toolchain in four tiers). Android arm64 0.3.1 runs on a
  Meta Quest 3 (NDK r27c, static and shared): every suite passes.
- Windows ARM64 has syntax checks only. macOS execution is not covered by the recorded
  validation.
- Containers require external synchronization except for the explicit SPSC queue contract.
- Allocation failure and contract panics are fatal, including in exception-free builds.

## 0.3.1 — 2026-12-04

Patch release: no interface change, same SOVERSION 0.3.

- Optional tracing pins CyInsightLib 0.1.1 (tag `v0.1.1`, commit `bc84472`: script functions,
  explicit scopes and coroutine tracks), now a public repository, and requires 0.1.1 from an
  installed package. CySokl's instrumentation uses it as is. Default builds still have no
  dependency.
- `String` growth paths (`append`, `appendFormat`, `insert`, `resize`) write into the buffer
  `grow()` returns. With tracing on, GCC 13 at `-O3` reported a write past the inline storage in
  `resize` (a false positive: the text had moved to the heap); the code now shows it.
- `scripts/build_android.py --trace [--cyinsight-source <dir>]` builds and runs the instrumented
  tests on a device, in its own build directory, without touching the standard prefixes.

## 0.3.0 — 2026-12-04

Additions requested by Cyngine, which had written them in its copy of CySokl 0.2.0 (`ec939d4`);
their public interface is unchanged, so the engine's code compiles against this release as is.
The minor version changes because exported symbols are added; the shared library is now
SOVERSION 0.3. `find_package(CySokl 0.2 ...)` still resolves to this release (`SameMajorVersion`),
but code that needs the types below must request 0.3.

- **Text** — `String` / `BasicString<A>` (`text/String.h`): growable, 15 bytes inline, allocator
  policy of the containers. `parseInteger`, `parseUnsigned`, `parseNumber`, `parseBool` and the
  ASCII helpers `trim`, `equalsIgnoreCase`, `findIgnoreCase`... (`text/Parse.h`).
- **Files** — `Path` (`io/Path.h`) and `cysokl::fs` (`io/FileSystem.h`): queries, directories,
  whole-file reads and writes, `writeFileAtomic`, `File`.
- **Threads and time** — `Mutex`, `ConditionVariable` (`thread/Mutex.h`), `Thread`, `thisThread`
  (`thread/Thread.h`), `monotonicNanoseconds`, `systemNanoseconds` (`time/Clock.h`).
- `CySokl.h` includes the seven new headers. Four new test suites (42 cases): `StringRegression`,
  `ParseRegression`, `FileSystemRegression`, `ThreadRegression`.
- `CYSOKL_TRACE_ENABLED` follows `CYINSIGHTLIB_ENABLED` and `CYSOKL_BUILD_SHIPPING` follows
  `CYNGINE_BUILD_SHIPPING` when they are not defined; neither changes anything when those macros
  are absent. Cyngine can now copy CySokl without editing it.
- Clang 23 reports `__COUNTER__` (used by `CY_ANON_VAR`) under `-Wpedantic`: the CMake build adds
  `-Wno-c2y-extensions` when the compiler knows it.
- `Assert_InjectableHandler` passes in Shipping, where `CY_ENSURE` reports nothing.
- `Uuid.cpp` compiles in a unity build: all sources can be grouped into one translation unit.
- `String::assign` with a view into the string itself copies at most what follows the offset.
  GCC 13 at `-O3` reported an overflow of the inline buffer there (the new code had only been
  compiled with Clang).
- Tests: `cysokl_trace_disabled` runs through the TSan launcher like the other tests, and the
  Windows ARM64 syntax check skips `TraceIntegration.cpp`, which needs the CyInsightLib SDK.
- `CYSOKL_CYNGINE_STRICT` / `CYSOKL_CYNGINE_TIER` reproduce the engine's compiler options and its
  four tiers; `scripts/validate_cyngine.py` runs them with the engine's Clang 23.1.7 toolchain;
  [docs/BuildManifest.md](docs/BuildManifest.md) lists what a foreign build system must know.

## 0.2.0 — 2026-11-29

Jalon 4: foundation additions. The minor version changes because template signatures change (the
containers gain an allocator parameter) and exported symbols are added; the shared library is now
SOVERSION 0.2. `find_package(CySokl 0.1 ...)` still resolves to this release (`SameMajorVersion`),
but code that needs the types below must request 0.2.

- **Allocators** — `Allocator` interface (`allocate` / sized `deallocate` / `reallocate` /
  `name`), `defaultAllocator()`, container policies `GlobalAllocator` (zero bytes) and
  `AllocatorRef` (one pointer), `allocatorNew` / `allocatorDelete`. `SmallVector`, `RingBuffer`,
  `SpscRingBuffer`, `DynamicBitset` (now `BasicDynamicBitset<A>`) and `HandlePool` take the policy
  as last template parameter; moves and swaps transfer the allocator with the buffer.
  `HandlePool` no longer uses `std::vector`.
- **Containers** — `Vector<T>`, `HashMap<K, V>`, `HashSet<K>`, `SlotMap<Handle, T>`.
- **Identity** — `hashOf` / `hashOfAll` / `Hasher` / `EqualTo`, `GenHandle::hash()`, `TypeId` /
  `typeName` / `TypeInfo` / `CY_STABLE_TYPE_NAME`.
- **Ownership** — `RefCounted`, `LocalRefCounted`, `IntrusivePtr`, `makeRef`.
- **Text** — `FixedString<N>`, UTF-8 / UTF-16 / UTF-32 / `wchar_t` transcoding (`Utf.h`).
- **Numerics** — `narrowCast`, `checkedCast`, `tryCast`, `saturateCast`, `fitsIn`, `roundTrips`,
  `addOverflow` / `subOverflow` / `mulOverflow`, `saturatingAdd` / `Sub` / `Mul`; `Pcg32`,
  `Xoshiro256`, `SplitMix64`.
- **Threading** — `SpinLock`, `LockGuard`.
- **Build tiers** — `CYSOKL_BUILD_DEBUG / DEVELOPMENT / SHIPPING`, `CYSOKL_BUILD_TIER_NAME`, CMake
  option `CYSOKL_BUILD_TIER`; `CY_ENSURE` reports are compiled out in Shipping
  (`CYSOKL_ENABLE_ENSURES`).
- **Tests** — `cysokl_foundation_regression`; the no-exceptions smoke test covers the new types.

## 0.1.0 — 2026-11-29

First complete implementation of the architecture plan (Jalons 0 → 3).

- **Jalon 0** — CMake 3.24 package (`CySokl::CySokl`), presets (MSVC, clang-cl, GCC, Clang,
  AppleClang, Android NDK), `Platform.h`, `Macros.h`, `Endian.h`, `Cpu.h` (CPUID + XCR0, HWCAP,
  sysctl, `IsProcessorFeaturePresent`, cores and caches), `Primitives.h`, `BitFlags.h`,
  `Version.h`, `AlignedAlloc.h` (+ allocation hooks), `ScopeGuard.h`, `Assert.h`.
- **Jalon 1** — `Status` / `Result<T>` / `CY_TRY`, `GenHandle` / `GenHandle64` / `HandlePool`,
  `Uuid` v4 / v5, `FunctionRef` / `SmallFunction`, XXH64 (one-shot, streaming, constexpr),
  FNV-1a, `Name` (sharded interning table, lock-free lookups, case-insensitive mode).
- **Jalon 2** — `Span`, `SmallVector`, `FixedVector`, `RingBuffer`, `SpscRingBuffer`,
  `FixedBitset`, `DynamicBitset`.
- **Jalon 3** — `cysokl_measurements`, three examples, `scripts/build.py`, `scripts/validate.py`,
  `scripts/build_android.py`, documentation and consumer handoff, install verification.
- **Shared build** — `CYSOKL_BUILD_SHARED=ON` produces a DLL / .so / .dylib (hidden visibility,
  `CYSOKL_API` exports, `CYSOKL_SHARED` propagated to consumers, SOVERSION 0.1) so that the
  executable, Cyngine Core and plugins share one process-wide state; covered by
  `cysokl_shared_state_across_modules` and the shared install check.
