// CySokl - Cpu.cpp
// Runtime CPU detection. All OS headers stay confined to this translation unit.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cysokl/platform/Cpu.h"
#include "cysokl/diag/Trace.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>

#if CYSOKL_ARCH_X86_FAMILY
#if CYSOKL_COMPILER_MSVC_ABI
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#elif CYSOKL_ARCH_ARM_FAMILY && CYSOKL_COMPILER_MSVC
#include <intrin.h> // __yield
#endif

#if CYSOKL_OS_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#elif CYSOKL_OS_APPLE
#include <sys/sysctl.h>
#include <sys/types.h>
#elif CYSOKL_OS_LINUX || CYSOKL_OS_ANDROID
#include <sched.h>
#include <sys/auxv.h>
#include <unistd.h>
#if CYSOKL_OS_ANDROID
#include <sys/system_properties.h>
#endif
#endif

namespace cysokl {
namespace {

// ---------------------------------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------------------------------
void copyString(char* dst, usize dstSize, const char* src) noexcept {
    if (dstSize == 0) {
        return;
    }
    usize n = 0;
    while (src != nullptr && src[n] != '\0' && n + 1 < dstSize) {
        dst[n] = src[n];
        ++n;
    }
    dst[n] = '\0';
}

/// Removes leading/trailing spaces in place (CPUID brand strings are space-padded).
[[maybe_unused]] void trimInPlace(char* s) noexcept {
    usize len = std::strlen(s);
    while (len > 0 && (s[len - 1] == ' ' || s[len - 1] == '\n' || s[len - 1] == '\t' || s[len - 1] == '\r')) {
        s[--len] = '\0';
    }
    usize start = 0;
    while (s[start] == ' ' || s[start] == '\t') {
        ++start;
    }
    if (start > 0) {
        std::memmove(s, s + start, len - start + 1);
    }
}

[[maybe_unused]] bool equalsIgnoreCase(const char* a, const char* b) noexcept {
    for (;; ++a, ++b) {
        char ca = *a;
        char cb = *b;
        if (ca >= 'A' && ca <= 'Z') {
            ca = static_cast<char>(ca - 'A' + 'a');
        }
        if (cb >= 'A' && cb <= 'Z') {
            cb = static_cast<char>(cb - 'A' + 'a');
        }
        if (ca != cb) {
            return false;
        }
        if (ca == '\0') {
            return true;
        }
    }
}

bool readEnv(const char* name, char* buffer, usize size) noexcept {
#if CYSOKL_OS_WINDOWS
    const DWORD n = GetEnvironmentVariableA(name, buffer, static_cast<DWORD>(size));
    return n > 0 && n < size;
#else
    const char* v = std::getenv(name);
    if (v == nullptr) {
        return false;
    }
    copyString(buffer, size, v);
    return true;
#endif
}

[[maybe_unused]] void setFeature(CpuFeature& set, CpuFeature f, bool enabled) noexcept { set = withFlags(set, f, enabled); }

// ---------------------------------------------------------------------------------------------------
// x86 / x64: CPUID + XGETBV
// ---------------------------------------------------------------------------------------------------
#if CYSOKL_ARCH_X86_FAMILY
struct CpuidRegs {
    u32 eax = 0, ebx = 0, ecx = 0, edx = 0;
};

CpuidRegs cpuid(u32 leaf, u32 subleaf = 0) noexcept {
    CpuidRegs r;
#if CYSOKL_COMPILER_MSVC_ABI
    int regs[4] = {};
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    r.eax = static_cast<u32>(regs[0]);
    r.ebx = static_cast<u32>(regs[1]);
    r.ecx = static_cast<u32>(regs[2]);
    r.edx = static_cast<u32>(regs[3]);
#else
    __cpuid_count(leaf, subleaf, r.eax, r.ebx, r.ecx, r.edx);
#endif
    return r;
}

/// XCR0 (extended control register 0): which register files the OS saves on context switch.
/// Only valid when CPUID.1:ECX.OSXSAVE[bit 27] is set.
u64 readXcr0() noexcept {
#if CYSOKL_COMPILER_MSVC
    return _xgetbv(0);
#else
    // Encoded XGETBV so that no -mxsave target flag is required (works for GCC, Clang, clang-cl).
    u32 eax = 0;
    u32 edx = 0;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0u));
    return (static_cast<u64>(edx) << 32) | eax;
#endif
}

constexpr bool bit(u32 reg, u32 index) noexcept { return ((reg >> index) & 1u) != 0; }

#if CYSOKL_OS_APPLE
bool appleSysctlFlag(const char* name) noexcept;
#endif

void detectX86(CpuInfo& info) noexcept {
    const CpuidRegs leaf0 = cpuid(0);
    const u32 maxLeaf = leaf0.eax;

    char vendor[13] = {};
    std::memcpy(vendor + 0, &leaf0.ebx, 4);
    std::memcpy(vendor + 4, &leaf0.edx, 4);
    std::memcpy(vendor + 8, &leaf0.ecx, 4);
    copyString(info.vendor, sizeof(info.vendor), vendor);

    CpuFeature f = CpuFeature::None;
    CpuidRegs leaf1;
    CpuidRegs leaf7;
    if (maxLeaf >= 1) {
        leaf1 = cpuid(1);
    }
    if (maxLeaf >= 7) {
        leaf7 = cpuid(7, 0);
    }
    const CpuidRegs ext0 = cpuid(0x80000000u);
    CpuidRegs ext1;
    if (ext0.eax >= 0x80000001u) {
        ext1 = cpuid(0x80000001u);
    }

    // OS support for extended register state.
    const bool osxsave = bit(leaf1.ecx, 27);
    const u64 xcr0 = osxsave ? readXcr0() : 0;
    // XCR0: bit1 = SSE (XMM), bit2 = AVX (YMM upper), bits 5..7 = opmask, ZMM_Hi256, Hi16_ZMM.
    info.osSupportsAvx = osxsave && (xcr0 & 0x6u) == 0x6u;
    info.osSupportsAvx512 = info.osSupportsAvx && (xcr0 & 0xE0u) == 0xE0u;
#if CYSOKL_OS_APPLE
    // macOS enables AVX-512 state lazily (on first use): XCR0 does not show it up-front, the kernel
    // reports availability through sysctl instead.
    if (info.osSupportsAvx && !info.osSupportsAvx512 && bit(leaf7.ebx, 16)) {
        info.osSupportsAvx512 = appleSysctlFlag("hw.optional.avx512f");
    }
#endif

    // SSE family (state always saved by any OS able to run x64 code).
    setFeature(f, CpuFeature::Sse2, bit(leaf1.edx, 26));
    setFeature(f, CpuFeature::Sse3, bit(leaf1.ecx, 0));
    setFeature(f, CpuFeature::Pclmul, bit(leaf1.ecx, 1));
    setFeature(f, CpuFeature::Ssse3, bit(leaf1.ecx, 9));
    setFeature(f, CpuFeature::Sse41, bit(leaf1.ecx, 19));
    setFeature(f, CpuFeature::Sse42, bit(leaf1.ecx, 20));
    setFeature(f, CpuFeature::Popcnt, bit(leaf1.ecx, 23));
    setFeature(f, CpuFeature::AesNi, bit(leaf1.ecx, 25));
    setFeature(f, CpuFeature::ShaNi, bit(leaf7.ebx, 29));

    // Scalar bit-manipulation extensions (no register-state requirement).
    setFeature(f, CpuFeature::Bmi1, bit(leaf7.ebx, 3));
    setFeature(f, CpuFeature::Bmi2, bit(leaf7.ebx, 8));
    setFeature(f, CpuFeature::Lzcnt, bit(ext1.ecx, 5));

    // AVX family: CPU bit AND OS YMM support.
    const bool avx = info.osSupportsAvx && bit(leaf1.ecx, 28);
    setFeature(f, CpuFeature::Avx, avx);
    setFeature(f, CpuFeature::Fma, avx && bit(leaf1.ecx, 12));
    setFeature(f, CpuFeature::F16c, avx && bit(leaf1.ecx, 29));
    setFeature(f, CpuFeature::Avx2, avx && bit(leaf7.ebx, 5));

    // AVX-512 family: CPU bit AND OS opmask/ZMM support.
    const bool avx512 = avx && info.osSupportsAvx512 && bit(leaf7.ebx, 16);
    setFeature(f, CpuFeature::Avx512F, avx512);
    setFeature(f, CpuFeature::Avx512DQ, avx512 && bit(leaf7.ebx, 17));
    setFeature(f, CpuFeature::Avx512CD, avx512 && bit(leaf7.ebx, 28));
    setFeature(f, CpuFeature::Avx512BW, avx512 && bit(leaf7.ebx, 30));
    setFeature(f, CpuFeature::Avx512VL, avx512 && bit(leaf7.ebx, 31));
    info.features = f;

    // CLFLUSH line size (CPUID.1:EBX[15:8] * 8): fallback for the cache line size.
    const u32 clflush = ((leaf1.ebx >> 8) & 0xFFu) * 8u;
    if (clflush >= 16 && clflush <= 256) {
        info.cacheLineSize = clflush;
    }

    // Brand string (leaves 0x80000002..4).
    if (ext0.eax >= 0x80000004u) {
        char brand[49] = {};
        for (u32 i = 0; i < 3; ++i) {
            const CpuidRegs r = cpuid(0x80000002u + i);
            std::memcpy(brand + i * 16 + 0, &r.eax, 4);
            std::memcpy(brand + i * 16 + 4, &r.ebx, 4);
            std::memcpy(brand + i * 16 + 8, &r.ecx, 4);
            std::memcpy(brand + i * 16 + 12, &r.edx, 4);
        }
        copyString(info.brand, sizeof(info.brand), brand);
        trimInPlace(info.brand);
    }
}
#endif // CYSOKL_ARCH_X86_FAMILY

// ---------------------------------------------------------------------------------------------------
// Apple: sysctl
// ---------------------------------------------------------------------------------------------------
#if CYSOKL_OS_APPLE
bool appleSysctlU64(const char* name, u64& out) noexcept {
    u64 value = 0;
    usize size = sizeof(value);
    if (sysctlbyname(name, &value, &size, nullptr, 0) != 0) {
        return false;
    }
    if (size == sizeof(u32)) {
        u32 v32 = 0;
        std::memcpy(&v32, &value, sizeof(v32));
        out = v32;
    } else if (size == sizeof(u64)) {
        out = value;
    } else {
        return false;
    }
    return true;
}

bool appleSysctlFlag(const char* name) noexcept {
    u64 v = 0;
    return appleSysctlU64(name, v) && v != 0;
}

void appleSysctlString(const char* name, char* out, usize outSize) noexcept {
    char buffer[128] = {};
    usize size = sizeof(buffer) - 1;
    if (sysctlbyname(name, buffer, &size, nullptr, 0) == 0) {
        copyString(out, outSize, buffer);
    }
}

u32 clampU32(u64 v) noexcept { return v > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<u32>(v); }

void detectAppleTopology(CpuInfo& info) noexcept {
    u64 v = 0;
    if (appleSysctlU64("hw.logicalcpu", v) && v > 0) {
        info.logicalCores = clampU32(v);
    }
    if (appleSysctlU64("hw.physicalcpu", v) && v > 0) {
        info.physicalCores = clampU32(v);
    }
    if (appleSysctlU64("hw.cachelinesize", v) && v > 0) {
        info.cacheLineSize = clampU32(v);
    }
    if (appleSysctlU64("hw.l1dcachesize", v)) {
        info.l1DataCacheBytes = clampU32(v);
    }
    if (appleSysctlU64("hw.l2cachesize", v)) {
        info.l2CacheBytes = clampU32(v);
    }
    if (appleSysctlU64("hw.l3cachesize", v)) {
        info.l3CacheBytes = clampU32(v);
    }
#if CYSOKL_ARCH_ARM64
    copyString(info.vendor, sizeof(info.vendor), "Apple");
    appleSysctlString("machdep.cpu.brand_string", info.brand, sizeof(info.brand));
    CpuFeature f = CpuFeature::Neon; // Mandatory in AArch64.
    setFeature(f, CpuFeature::ArmFp16, appleSysctlFlag("hw.optional.arm.FEAT_FP16") ||
                                           appleSysctlFlag("hw.optional.neon_fp16"));
    setFeature(f, CpuFeature::ArmDotProd, appleSysctlFlag("hw.optional.arm.FEAT_DotProd"));
    setFeature(f, CpuFeature::ArmCrc32, appleSysctlFlag("hw.optional.armv8_crc32"));
    setFeature(f, CpuFeature::ArmAes, appleSysctlFlag("hw.optional.arm.FEAT_AES"));
    setFeature(f, CpuFeature::ArmSha2, appleSysctlFlag("hw.optional.arm.FEAT_SHA256") ||
                                           appleSysctlFlag("hw.optional.armv8_2_sha512"));
    info.features = f; // Apple cores have no SVE.
#endif
}
#endif // CYSOKL_OS_APPLE

// ---------------------------------------------------------------------------------------------------
// Linux / Android: sysfs + auxv
// ---------------------------------------------------------------------------------------------------
#if CYSOKL_OS_LINUX || CYSOKL_OS_ANDROID
bool readFileLine(const char* path, char* buffer, usize size) noexcept {
    FILE* file = std::fopen(path, "r");
    if (file == nullptr) {
        return false;
    }
    const bool ok = std::fgets(buffer, static_cast<int>(size), file) != nullptr;
    std::fclose(file);
    if (ok) {
        trimInPlace(buffer);
    }
    return ok;
}

bool readFileU64(const char* path, u64& out) noexcept {
    char line[64] = {};
    if (!readFileLine(path, line, sizeof(line))) {
        return false;
    }
    char* end = nullptr;
    const unsigned long long v = std::strtoull(line, &end, 10);
    if (end == line) {
        return false;
    }
    out = v;
    return true;
}

/// Parses sysfs sizes such as "32K", "1024K", "8M".
bool readFileSize(const char* path, u64& out) noexcept {
    char line[64] = {};
    if (!readFileLine(path, line, sizeof(line))) {
        return false;
    }
    char* end = nullptr;
    unsigned long long v = std::strtoull(line, &end, 10);
    if (end == line) {
        return false;
    }
    if (*end == 'K' || *end == 'k') {
        v *= 1024ull;
    } else if (*end == 'M' || *end == 'm') {
        v *= 1024ull * 1024ull;
    } else if (*end == 'G' || *end == 'g') {
        v *= 1024ull * 1024ull * 1024ull;
    }
    out = v;
    return true;
}

u32 clampU32(u64 v) noexcept { return v > 0xFFFFFFFFull ? 0xFFFFFFFFu : static_cast<u32>(v); }

void detectLinuxTopology(CpuInfo& info) noexcept {
    // Logical: CPUs this process may run on (respects taskset / cgroup cpusets).
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        const int count = CPU_COUNT(&set);
        if (count > 0) {
            info.logicalCores = static_cast<u32>(count);
        }
    } else {
        const long online = sysconf(_SC_NPROCESSORS_ONLN);
        if (online > 0) {
            info.logicalCores = static_cast<u32>(online);
        }
    }

    // Physical: unique (package, core) pairs over the CPUs of the affinity set.
    constexpr u32 kMaxTracked = 1024;
    static thread_local u64 pairs[kMaxTracked];
    u32 uniqueCount = 0;
    bool topologyOk = true;
    for (usize cpu = 0; cpu < static_cast<usize>(CPU_SETSIZE); ++cpu) {
        if (!CPU_ISSET(cpu, &set)) {
            continue;
        }
        char path[128];
        u64 package = 0;
        u64 core = 0;
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%zu/topology/physical_package_id", cpu);
        const bool havePackage = readFileU64(path, package);
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%zu/topology/core_id", cpu);
        if (!readFileU64(path, core)) {
            topologyOk = false;
            break;
        }
        if (!havePackage) {
            package = 0;
        }
        const u64 key = (package << 32) | (core & 0xFFFFFFFFull);
        bool found = false;
        for (u32 i = 0; i < uniqueCount; ++i) {
            if (pairs[i] == key) {
                found = true;
                break;
            }
        }
        if (!found) {
            if (uniqueCount == kMaxTracked) {
                topologyOk = false;
                break;
            }
            pairs[uniqueCount++] = key;
        }
    }
    info.physicalCores = (topologyOk && uniqueCount > 0) ? uniqueCount : info.logicalCores;

    // Caches of cpu0.
    for (u32 index = 0; index < 8; ++index) {
        char path[128];
        u64 level = 0;
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%u/level", index);
        if (!readFileU64(path, level)) {
            break;
        }
        char type[32] = {};
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%u/type", index);
        readFileLine(path, type, sizeof(type));
        const bool isData = std::strcmp(type, "Data") == 0 || std::strcmp(type, "Unified") == 0;
        if (!isData) {
            continue;
        }
        u64 size = 0;
        std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%u/size", index);
        readFileSize(path, size);
        if (level == 1) {
            info.l1DataCacheBytes = clampU32(size);
            u64 line = 0;
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu0/cache/index%u/coherency_line_size",
                          index);
            if (readFileU64(path, line) && line >= 16 && line <= 256) {
                info.cacheLineSize = static_cast<u32>(line);
            }
        } else if (level == 2) {
            info.l2CacheBytes = clampU32(size);
        } else if (level == 3) {
            info.l3CacheBytes = clampU32(size);
        }
    }
}

#if CYSOKL_ARCH_ARM64 || CYSOKL_ARCH_ARM32
/// Arm Ltd. core names by MIDR part number (implementer 0x41).
const char* armCoreName(unsigned long part) noexcept {
    switch (part) {
    case 0xD03: return "Cortex-A53";
    case 0xD04: return "Cortex-A35";
    case 0xD05: return "Cortex-A55";
    case 0xD07: return "Cortex-A57";
    case 0xD08: return "Cortex-A72";
    case 0xD09: return "Cortex-A73";
    case 0xD0A: return "Cortex-A75";
    case 0xD0B: return "Cortex-A76";
    case 0xD0C: return "Neoverse-N1";
    case 0xD0D: return "Cortex-A77";
    case 0xD40: return "Neoverse-V1";
    case 0xD41: return "Cortex-A78";
    case 0xD44: return "Cortex-X1";
    case 0xD46: return "Cortex-A510";
    case 0xD47: return "Cortex-A710";
    case 0xD48: return "Cortex-X2";
    case 0xD49: return "Neoverse-N2";
    case 0xD4B: return "Cortex-A78C";
    case 0xD4D: return "Cortex-A715";
    case 0xD4E: return "Cortex-X3";
    case 0xD4F: return "Neoverse-V2";
    case 0xD80: return "Cortex-A520";
    case 0xD81: return "Cortex-A720";
    case 0xD82: return "Cortex-X4";
    default: return nullptr;
    }
}

#if CYSOKL_OS_ANDROID
/// SoC name from the Android system properties (ro.soc.* exists since Android 12).
void androidSocName(char* out, usize outSize) noexcept {
    char manufacturer[PROP_VALUE_MAX] = {};
    char model[PROP_VALUE_MAX] = {};
    __system_property_get("ro.soc.manufacturer", manufacturer);
    __system_property_get("ro.soc.model", model);
    if (model[0] != '\0') {
        char combined[2 * PROP_VALUE_MAX + 2] = {};
        std::snprintf(combined, sizeof(combined), "%s%s%s", manufacturer, manufacturer[0] != '\0' ? " " : "", model);
        copyString(out, outSize, combined);
        return;
    }
    char platform[PROP_VALUE_MAX] = {};
    if (__system_property_get("ro.board.platform", platform) > 0 || __system_property_get("ro.hardware", platform) > 0) {
        copyString(out, outSize, platform);
    }
}
#endif

void detectLinuxArm(CpuInfo& info) noexcept {
    const unsigned long hwcap = getauxval(16 /* AT_HWCAP */);
    const unsigned long hwcap2 = getauxval(26 /* AT_HWCAP2 */);
    CpuFeature f = CpuFeature::None;
#if CYSOKL_ARCH_ARM64
    // Bit values from the stable Linux UAPI <asm/hwcap.h> (arm64).
    setFeature(f, CpuFeature::Neon, (hwcap & (1ul << 1)) != 0);      // HWCAP_ASIMD
    setFeature(f, CpuFeature::ArmAes, (hwcap & (1ul << 3)) != 0);    // HWCAP_AES
    setFeature(f, CpuFeature::ArmSha2, (hwcap & (1ul << 6)) != 0);   // HWCAP_SHA2
    setFeature(f, CpuFeature::ArmCrc32, (hwcap & (1ul << 7)) != 0);  // HWCAP_CRC32
    setFeature(f, CpuFeature::ArmFp16, (hwcap & (1ul << 10)) != 0);  // HWCAP_ASIMDHP
    setFeature(f, CpuFeature::ArmDotProd, (hwcap & (1ul << 20)) != 0); // HWCAP_ASIMDDP
    setFeature(f, CpuFeature::Sve, (hwcap & (1ul << 22)) != 0);      // HWCAP_SVE
    setFeature(f, CpuFeature::Sve2, (hwcap2 & (1ul << 1)) != 0);     // HWCAP2_SVE2
    // Cache line fallback: CTR_EL0.DminLine (user-readable on Linux) = log2(words) of smallest line.
    if (info.cacheLineSize == 0 || info.l1DataCacheBytes == 0) {
        u64 ctr = 0;
        __asm__ volatile("mrs %0, ctr_el0" : "=r"(ctr));
        const u32 line = 4u << ((ctr >> 16) & 0xFu);
        if (line >= 16 && line <= 256) {
            info.cacheLineSize = line;
        }
    }
#else
    setFeature(f, CpuFeature::Neon, (hwcap & (1ul << 12)) != 0);     // HWCAP_NEON (arm32)
    setFeature(f, CpuFeature::ArmAes, (hwcap2 & (1ul << 0)) != 0);   // HWCAP2_AES
    setFeature(f, CpuFeature::ArmSha2, (hwcap2 & (1ul << 3)) != 0);  // HWCAP2_SHA2
    setFeature(f, CpuFeature::ArmCrc32, (hwcap2 & (1ul << 4)) != 0); // HWCAP2_CRC32
#endif
    info.features = f;

    // Vendor / brand from /proc/cpuinfo ("CPU implementer", "CPU part", "Hardware", "model name").
    unsigned long parts[4] = {};
    usize partCount = 0;
    bool armDesigned = false;
    FILE* file = std::fopen("/proc/cpuinfo", "r");
    if (file != nullptr) {
        char line[256];
        while (std::fgets(line, sizeof(line), file) != nullptr) {
            const char* colon = std::strchr(line, ':');
            if (colon == nullptr) {
                continue;
            }
            char value[192];
            copyString(value, sizeof(value), colon + 1);
            trimInPlace(value);
            if (std::strncmp(line, "CPU implementer", 15) == 0 && info.vendor[0] == '\0') {
                const unsigned long impl = std::strtoul(value, nullptr, 0);
                const char* name = "ARM-compatible";
                switch (impl) {
                case 0x41: name = "ARM"; break;
                case 0x42: name = "Broadcom"; break;
                case 0x48: name = "HiSilicon"; break;
                case 0x4E: name = "NVIDIA"; break;
                case 0x51: name = "Qualcomm"; break;
                case 0x53: name = "Samsung"; break;
                case 0x61: name = "Apple"; break;
                case 0x6D: name = "Microsoft"; break;
                case 0xC0: name = "Ampere"; break;
                default: break;
                }
                copyString(info.vendor, sizeof(info.vendor), name);
                armDesigned = impl == 0x41;
            } else if (std::strncmp(line, "CPU part", 8) == 0) {
                const unsigned long part = std::strtoul(value, nullptr, 0);
                bool seen = false;
                for (usize i = 0; i < partCount; ++i) {
                    seen = seen || parts[i] == part;
                }
                if (!seen && partCount < 4) {
                    parts[partCount++] = part;
                }
            } else if ((std::strncmp(line, "Hardware", 8) == 0 || std::strncmp(line, "model name", 10) == 0) &&
                       info.brand[0] == '\0') {
                copyString(info.brand, sizeof(info.brand), value);
            }
        }
        std::fclose(file);
    }
#if CYSOKL_OS_ANDROID
    if (info.brand[0] == '\0') {
        androidSocName(info.brand, sizeof(info.brand));
    }
#endif
    // Last resort: list the core types ("Cortex-A78C + Cortex-A55").
    if (info.brand[0] == '\0' && armDesigned) {
        char composed[64] = {};
        usize length = 0;
        for (usize i = 0; i < partCount; ++i) {
            const char* core = armCoreName(parts[i]);
            if (core == nullptr) {
                continue;
            }
            const int written = std::snprintf(composed + length, sizeof(composed) - length, "%s%s",
                                              length > 0 ? " + " : "", core);
            if (written < 0 || static_cast<usize>(written) >= sizeof(composed) - length) {
                break;
            }
            length += static_cast<usize>(written);
        }
        copyString(info.brand, sizeof(info.brand), composed);
    }
}
#endif
#endif // CYSOKL_OS_LINUX || CYSOKL_OS_ANDROID

// ---------------------------------------------------------------------------------------------------
// Windows: GetLogicalProcessorInformationEx (+ IsProcessorFeaturePresent on ARM64)
// ---------------------------------------------------------------------------------------------------
#if CYSOKL_OS_WINDOWS
void detectWindowsTopology(CpuInfo& info) noexcept {
    DWORD length = 0;
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &length);
    if (length == 0) {
        return;
    }
    auto* buffer = static_cast<unsigned char*>(std::malloc(length));
    if (buffer == nullptr) {
        return;
    }
    if (GetLogicalProcessorInformationEx(RelationAll, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer),
                                         &length)) {
        u32 physical = 0;
        u32 logical = 0;
        for (DWORD offset = 0; offset < length;) {
            const auto* entry = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buffer + offset);
            if (entry->Size == 0) {
                break;
            }
            if (entry->Relationship == RelationProcessorCore) {
                ++physical;
                for (WORD g = 0; g < entry->Processor.GroupCount; ++g) {
                    logical += popcount(static_cast<u64>(entry->Processor.GroupMask[g].Mask));
                }
            } else if (entry->Relationship == RelationCache) {
                const CACHE_RELATIONSHIP& cache = entry->Cache;
                const bool isData = cache.Type == CacheData || cache.Type == CacheUnified;
                if (isData) {
                    if (cache.Level == 1 && info.l1DataCacheBytes == 0) {
                        info.l1DataCacheBytes = cache.CacheSize;
                        if (cache.LineSize >= 16 && cache.LineSize <= 256) {
                            info.cacheLineSize = cache.LineSize;
                        }
                    } else if (cache.Level == 2 && cache.CacheSize > info.l2CacheBytes) {
                        info.l2CacheBytes = cache.CacheSize;
                    } else if (cache.Level == 3 && cache.CacheSize > info.l3CacheBytes) {
                        info.l3CacheBytes = cache.CacheSize;
                    }
                }
            }
            offset += entry->Size;
        }
        if (physical > 0) {
            info.physicalCores = physical;
        }
        if (logical > 0) {
            info.logicalCores = logical;
        }
    }
    std::free(buffer);
}

#if CYSOKL_ARCH_ARM64
void detectWindowsArm(CpuInfo& info) noexcept {
    // PF_* values from winnt.h; numeric literals keep older SDKs building.
    CpuFeature f = CpuFeature::Neon; // Mandatory on Windows ARM64.
    setFeature(f, CpuFeature::ArmAes, IsProcessorFeaturePresent(30) != 0);     // PF_ARM_V8_CRYPTO_INSTRUCTIONS_AVAILABLE
    setFeature(f, CpuFeature::ArmSha2, IsProcessorFeaturePresent(30) != 0);
    setFeature(f, CpuFeature::ArmCrc32, IsProcessorFeaturePresent(31) != 0);   // PF_ARM_V8_CRC32_INSTRUCTIONS_AVAILABLE
    setFeature(f, CpuFeature::ArmDotProd, IsProcessorFeaturePresent(43) != 0); // PF_ARM_V82_DP_INSTRUCTIONS_AVAILABLE
    setFeature(f, CpuFeature::Sve, IsProcessorFeaturePresent(46) != 0);        // PF_ARM_SVE_INSTRUCTIONS_AVAILABLE
    setFeature(f, CpuFeature::Sve2, IsProcessorFeaturePresent(47) != 0);       // PF_ARM_SVE2_INSTRUCTIONS_AVAILABLE
    info.features = f;
    copyString(info.vendor, sizeof(info.vendor), "ARM-compatible");
}
#endif
#endif // CYSOKL_OS_WINDOWS

// ---------------------------------------------------------------------------------------------------
// Backend selection
// ---------------------------------------------------------------------------------------------------
enum class BackendFamily : u8 { Scalar, X86, Arm };

constexpr BackendFamily familyOf(CpuBackend b) noexcept {
    switch (b) {
    case CpuBackend::Sse2:
    case CpuBackend::Sse42:
    case CpuBackend::Avx2:
    case CpuBackend::Avx512: return BackendFamily::X86;
    case CpuBackend::Neon:
    case CpuBackend::Sve: return BackendFamily::Arm;
    case CpuBackend::Scalar: break;
    }
    return BackendFamily::Scalar;
}

CpuBackend computeBestBackend(const CpuInfo& info) noexcept {
    constexpr CpuBackend kOrder[] = {CpuBackend::Avx512, CpuBackend::Avx2, CpuBackend::Sse42, CpuBackend::Sse2,
                                     CpuBackend::Sve,    CpuBackend::Neon};
    for (const CpuBackend b : kOrder) {
        if (info.supports(b)) {
            return b;
        }
    }
    return CpuBackend::Scalar;
}

constexpr u8 kNoLimit = 0xFF;
std::atomic<u8> gBackendLimit{kNoLimit};

CpuInfo detectCpu() noexcept {
    CYSOKL_TRACE_SCOPE("CySokl/Cpu/Detect");
    CpuInfo info;
    const unsigned hc = std::thread::hardware_concurrency();
    info.logicalCores = hc > 0 ? hc : 1u;
    info.physicalCores = info.logicalCores;

#if CYSOKL_ARCH_X64
    info.architecture = Architecture::X64;
#elif CYSOKL_ARCH_X86
    info.architecture = Architecture::X86;
#elif CYSOKL_ARCH_ARM64
    info.architecture = Architecture::Arm64;
#elif CYSOKL_ARCH_ARM32
    info.architecture = Architecture::Arm32;
#elif CYSOKL_ARCH_WASM
    info.architecture = Architecture::Wasm;
#elif CYSOKL_ARCH_RISCV64
    info.architecture = Architecture::RiscV64;
#endif

#if CYSOKL_ARCH_X86_FAMILY
    detectX86(info);
#endif

#if CYSOKL_OS_WINDOWS
    detectWindowsTopology(info);
#if CYSOKL_ARCH_ARM64
    detectWindowsArm(info);
#endif
#elif CYSOKL_OS_APPLE
    detectAppleTopology(info);
#elif CYSOKL_OS_LINUX || CYSOKL_OS_ANDROID
    detectLinuxTopology(info);
#if CYSOKL_ARCH_ARM64 || CYSOKL_ARCH_ARM32
    detectLinuxArm(info);
#endif
#endif

#if CYSOKL_ARCH_ARM64
    // AdvSIMD is architecturally mandatory in AArch64 (all supported OSes enable it).
    info.features |= CpuFeature::Neon;
#endif

    if (info.vendor[0] == '\0') {
        copyString(info.vendor, sizeof(info.vendor), "Unknown");
    }
    if (info.logicalCores == 0) {
        info.logicalCores = 1;
    }
    if (info.physicalCores == 0 || info.physicalCores > info.logicalCores) {
        info.physicalCores = info.logicalCores;
    }
    if (info.cacheLineSize == 0) {
        info.cacheLineSize = 64;
    }
    info.bestBackend = computeBestBackend(info);

    char env[32] = {};
    CpuBackend limit = CpuBackend::Scalar;
    if (readEnv("CYSOKL_MAX_CPU_BACKEND", env, sizeof(env)) && parseCpuBackend(env, limit)) {
        gBackendLimit.store(static_cast<u8>(limit), std::memory_order_relaxed);
    }
    return info;
}

} // namespace

// ---------------------------------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------------------------------
CpuFeature requiredFeatures(CpuBackend backend) noexcept {
    switch (backend) {
    case CpuBackend::Scalar: return CpuFeature::None;
    case CpuBackend::Sse2: return CpuFeature::Sse2;
    case CpuBackend::Sse42: return kSse42TierFeatures;
    case CpuBackend::Avx2: return kAvx2TierFeatures;
    case CpuBackend::Avx512: return kAvx512TierFeatures;
    case CpuBackend::Neon: return CpuFeature::Neon;
    case CpuBackend::Sve: return CpuFeature::Neon | CpuFeature::Sve;
    }
    return CpuFeature::None;
}

bool CpuInfo::supports(CpuBackend backend) const noexcept {
    if (backend == CpuBackend::Scalar) {
        return true;
    }
    const BackendFamily family = familyOf(backend);
    const bool isX86 = architecture == Architecture::X64 || architecture == Architecture::X86;
    const bool isArm = architecture == Architecture::Arm64 || architecture == Architecture::Arm32;
    if ((family == BackendFamily::X86 && !isX86) || (family == BackendFamily::Arm && !isArm)) {
        return false;
    }
    return hasAll(features, requiredFeatures(backend));
}

const CpuInfo& cpuInfo() noexcept {
    static const CpuInfo info = detectCpu();
    return info;
}

bool hasCpuFeature(CpuFeature f) noexcept { return cpuInfo().has(f); }

CpuBackend activeCpuBackend() noexcept {
    const CpuBackend best = cpuInfo().bestBackend;
    const u8 rawLimit = gBackendLimit.load(std::memory_order_relaxed);
    if (rawLimit == kNoLimit) {
        return best;
    }
    const auto limit = static_cast<CpuBackend>(rawLimit);
    if (limit == CpuBackend::Scalar) {
        return CpuBackend::Scalar;
    }
    if (familyOf(limit) != familyOf(best)) {
        return best; // Foreign ISA family (or best is Scalar): nothing to clamp.
    }
    // Tiers are nested and ordered within a family: clamping is a min().
    return static_cast<u8>(limit) < static_cast<u8>(best) ? limit : best;
}

CpuBackend setMaxCpuBackend(CpuBackend limit) noexcept {
    (void)cpuInfo(); // Make sure detection (and its env read) cannot overwrite this call later.
    gBackendLimit.store(static_cast<u8>(limit), std::memory_order_relaxed);
    return activeCpuBackend();
}

void resetMaxCpuBackend() noexcept {
    (void)cpuInfo();
    gBackendLimit.store(kNoLimit, std::memory_order_relaxed);
}

const char* toString(Architecture a) noexcept {
    switch (a) {
    case Architecture::Unknown: return "unknown";
    case Architecture::X86: return "x86";
    case Architecture::X64: return "x64";
    case Architecture::Arm32: return "arm32";
    case Architecture::Arm64: return "arm64";
    case Architecture::Wasm: return "wasm";
    case Architecture::RiscV64: return "riscv64";
    }
    return "unknown";
}

const char* toString(CpuBackend b) noexcept {
    switch (b) {
    case CpuBackend::Scalar: return "scalar";
    case CpuBackend::Sse2: return "sse2";
    case CpuBackend::Sse42: return "sse42";
    case CpuBackend::Avx2: return "avx2";
    case CpuBackend::Avx512: return "avx512";
    case CpuBackend::Neon: return "neon";
    case CpuBackend::Sve: return "sve";
    }
    return "unknown";
}

const char* toString(CpuFeature f) noexcept {
    switch (f) {
    case CpuFeature::None: return "none";
    case CpuFeature::Sse2: return "sse2";
    case CpuFeature::Sse3: return "sse3";
    case CpuFeature::Ssse3: return "ssse3";
    case CpuFeature::Sse41: return "sse4.1";
    case CpuFeature::Sse42: return "sse4.2";
    case CpuFeature::Popcnt: return "popcnt";
    case CpuFeature::Avx: return "avx";
    case CpuFeature::Avx2: return "avx2";
    case CpuFeature::Fma: return "fma";
    case CpuFeature::F16c: return "f16c";
    case CpuFeature::Bmi1: return "bmi1";
    case CpuFeature::Bmi2: return "bmi2";
    case CpuFeature::Lzcnt: return "lzcnt";
    case CpuFeature::Avx512F: return "avx512f";
    case CpuFeature::Avx512CD: return "avx512cd";
    case CpuFeature::Avx512BW: return "avx512bw";
    case CpuFeature::Avx512DQ: return "avx512dq";
    case CpuFeature::Avx512VL: return "avx512vl";
    case CpuFeature::AesNi: return "aes-ni";
    case CpuFeature::Pclmul: return "pclmul";
    case CpuFeature::ShaNi: return "sha-ni";
    case CpuFeature::Neon: return "neon";
    case CpuFeature::ArmFp16: return "fp16";
    case CpuFeature::ArmDotProd: return "dotprod";
    case CpuFeature::ArmCrc32: return "crc32";
    case CpuFeature::ArmAes: return "aes";
    case CpuFeature::ArmSha2: return "sha2";
    case CpuFeature::Sve: return "sve";
    case CpuFeature::Sve2: return "sve2";
    }
    return popcount(toUnderlying(f)) > 1 ? "multiple" : "unknown";
}

bool parseCpuBackend(const char* text, CpuBackend& out) noexcept {
    if (text == nullptr) {
        return false;
    }
    constexpr CpuBackend kAll[] = {CpuBackend::Scalar, CpuBackend::Sse2,   CpuBackend::Sse42, CpuBackend::Avx2,
                                   CpuBackend::Avx512, CpuBackend::Neon,   CpuBackend::Sve};
    for (const CpuBackend b : kAll) {
        if (equalsIgnoreCase(text, toString(b))) {
            out = b;
            return true;
        }
    }
    if (equalsIgnoreCase(text, "sse4.2") || equalsIgnoreCase(text, "sse4_2")) {
        out = CpuBackend::Sse42;
        return true;
    }
    return false;
}

void cpuRelax() noexcept {
#if CYSOKL_ARCH_X86_FAMILY
#if CYSOKL_COMPILER_MSVC_ABI
    _mm_pause();
#else
    __builtin_ia32_pause();
#endif
#elif CYSOKL_ARCH_ARM64 || CYSOKL_ARCH_ARM32
#if CYSOKL_COMPILER_MSVC
    __yield();
#else
    __asm__ volatile("yield");
#endif
#endif
}

} // namespace cysokl
