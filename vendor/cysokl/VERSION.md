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

For CySokl 0.5.0 integration instructions, see the English/French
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
  version 0.3 adds exported symbols and moves the shared SOVERSION to 0.3; version 0.4 adds
  exported symbols and a member of `AllocatorHooks`, and moves it to 0.4; version 0.5 places the
  entries of `HashMap` and `HashSet` differently, and moves it to 0.5.
- Windows x64 and Linux x64 have recorded 0.5.0 validation (MSVC, clang-cl, GCC, Clang 18 and
  the Cyngine Clang 23.1.7 toolchain in four tiers). Android arm64 0.5.0 runs on a
  Meta Quest 3 (NDK r27c, static and shared): every suite passes.
- Windows ARM64 has syntax checks only. macOS execution is not covered by the recorded
  validation.
- Containers require external synchronization except for the explicit SPSC queue contract.
- Allocation failure and contract panics are fatal, including in exception-free builds.

## 0.5.0 — 2026-12-22

Corrections from the audit of 2026-12-22 (B1 to B10, O1, A1). No public signature changes: existing
code compiles unchanged. The minor version changes because `HashMap` and `HashSet` place their
entries differently, so modules built with 0.4.0 cannot share one with this release: the shared
library is now SOVERSION 0.5. `find_package(CySokl 0.4 ...)` still resolves to this release
(`SameMajorVersion`).

Fixes:

- `SlotMap`, `HandlePool`, `DynamicBitset`: a moved-from object kept its counters (free list,
  retired slots, live handles, number of bits) while its storage was gone, so using it again read
  out of bounds. It is now empty and can be used again like a new one.
- `Vector`, `SmallVector`: a size whose byte count does not fit in 64 bits (`reserve`, `resize`,
  `assign`, `insert`) wrapped to a small block with a huge capacity, and the next writes corrupted
  the heap. It now ends in the documented out-of-memory panic. The same holds for
  `FixedVector::insert(pos, count, value)`, whose capacity check could wrap, and for a
  `DynamicBitset` of nearly 2^64 bits, which got no storage at all.
- `RingBuffer::reserve` and `SpscRingBuffer`: a capacity above 2^63, which no power of two can hold,
  silently gave a ring of one slot. It now ends in the out-of-memory panic too.
- `Vector`, `SmallVector`: `insert` of several elements and `resize` reallocated to the exact size,
  so that growing in small steps copied everything each time (quadratic), `DynamicBitset::pushBack`
  included. They now double the block like `push_back`. The first heap block of a vector and
  `reserve` keep the exact size; `capacity()` after a later `resize` or `insert` can be up to twice
  what it was.
- `HashMap`, `HashSet`: inserting the entries of one table into another without `reserve` was
  quadratic at some loads (the keys arrive in slot order and piled up on one side). The capacity
  now takes part in the choice of the slot. Merging two large tables of the same capacity still
  needs `reserve` with the total first.
- `FixedString::appendFormat` with an argument that points into the string itself (`"%s"` of its
  own `c_str()`) read what was being written: `"ab"` followed by `"x%s"` gave `abxabx`. It now
  gives `abxab`, as `String` does since 0.4.0. The output goes through a buffer of the string's
  capacity on the stack.
- `Path::replaceExtension` with a part of the path itself (`p.replaceExtension(p.extension())`,
  `p.stem()`...) cut the path before reading the argument: `dir/file.txt` became `dir/file..`
  followed by a zero byte and the rest of the old extension. The argument is now copied first.
- `rangeFloat(minimum, maximum)` of the random generators could return `maximum`, documented as
  excluded, when the last draws rounded up to it (about one draw in 14 million for `[1, 2)`). It
  now returns the `f32` just below. All other draws keep their value.
- `fs::remove` and `fs::removeAll` on Windows failed on a read-only file or directory (a Git
  object, for example) after 0.13 s of useless retries. They now remove it at once, as on POSIX,
  without changing the attribute of its other hard links.
- `fs::copyFile` on POSIX created every copy with the permissions 0644: a script was no longer
  executable, a private file (0600) became readable by all. The copy now has the permissions of
  the source, as on Windows. A copy that fails halfway (full disk, read error) no longer leaves a
  truncated file.
- `fs::writeFileAtomic` on POSIX replaced a file by one with the permissions 0644, whatever the old
  one had. The new file now keeps the permissions of the file it replaces.
- `Thread::Desc::stackSize` on Windows was the memory committed at once, not the size of the stack:
  asking for 256 KiB still reserved the 1 MiB of the executable, asking for 8 MiB used 8 MiB
  immediately. It is now the reserve, as on POSIX. A size over 32 bits (it was cut silently), or one
  that POSIX refuses (the default stack was used silently), makes `start` return `InvalidArgument`.

Speed:

- `Vector`, `SmallVector`, `FixedVector`: ranges of trivially copyable elements are copied and
  filled in one block instead of element by element. On 100 MiB of `u8`, `assign` takes 8 ms
  instead of 90 ms and a fill 5 ms instead of 56 ms, like `std::vector`.

Changes in results and binary compatibility:

- Outside Windows, files made by `copyFile` and `writeFileAtomic` have the permissions of the source
  or of the file they replace, no longer always 0644.
- **The iteration order of `HashMap` and `HashSet` changes once.** It was and remains unspecified,
  and is the same in every run for the same operations. Anything written in that order (files,
  hashes of a content, reference results) differs from 0.4.0.
- A `HashMap` or `HashSet` filled by code built with 0.4.0 headers cannot be read by code built
  with these: rebuild together all modules that share one.

## 0.4.0 — 2026-12-16

Corrections and additions made by Cyngine in its copy of CySokl 0.3.1 (`a2a6c2d`), second
handoff of 2026-12-13, plus `fs::sameFile` (engine milestone 16). Existing code compiles
unchanged. The minor version changes because exported symbols are added and `AllocatorHooks`
gains a member: the shared library is now SOVERSION 0.4. `find_package(CySokl 0.3 ...)` still
resolves to this release (`SameMajorVersion`).

Fixes:

- `String`: assigning an empty text (`= ""`, `assign({})`, copying an empty `String`) reset the
  length but did not write the terminator: `c_str()` still showed the old text.
- `String::appendFormat` with an argument that points into the string itself (`"%s"` of its own
  `c_str()`): the output overwrote the text while it was read, and when the result needed a
  larger block the argument was read after the old block was freed. The text is now formatted
  beside its terminator, or into the new block while the old one is alive.
- `thisThread::sleepFor` on Windows: a high-resolution waitable timer per thread
  (`CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`) instead of `Sleep()`. One millisecond asked now lasts
  about 1.7 ms instead of 15.5 ms (one system tick); `Sleep()` remains the fallback.
- `fs::copyFile` on POSIX: copying a file onto itself (same name, or two names of one file)
  emptied it, because the destination was opened for writing before the source was read. It is
  now refused (`InvalidArgument`) and the file keeps its content, as on Windows.
- `parseNumber` takes `std::from_chars` wherever the standard library has it for floating-point
  numbers: `CYSOKL_HAS_FLOAT_CHARCONV` (`text/Parse.h`) is also 1 with libc++ 20 and later outside
  Apple, which does not define `__cpp_lib_to_chars`. The Android NDK r30 used to take the
  `strtod` fallback, which refuses subnormal numbers.

Additions:

- `thread/AddressWait.h`: `waitOnAddress`, `wakeOneOnAddress`, `wakeAllOnAddress` on a
  `std::atomic<u32>` (`WaitOnAddress` on Windows, `futex` on Linux and Android, `__ulock_wait` on
  macOS, not compiled there yet). Windows links `synchronization`.
- `processAlloc(size, alignment)` and the optional `AllocatorHooks::allocateForProcess`: memory
  kept until the process ends. The `Name` table takes its blocks there, so that a host that counts
  its memory at exit no longer sees it as a leak.
- `fs::sameFile(a, b)`: true when two paths lead to one file or directory however they are
  written (volume and file number, not text).

Tests: 8 new test cases (147 in the nine suites, 139 before) and new checks in two existing ones.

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
