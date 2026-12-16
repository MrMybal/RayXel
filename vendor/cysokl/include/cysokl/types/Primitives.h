// CySokl - Primitives.h
// Fixed-width primitive aliases and memory-size literals.
//
//   using namespace cysokl::primitives;   // pulls only the aliases (i8..u64, f32, f64, usize, ...)
//   using namespace cysokl::literals;     // pulls 4_KB, 16_MB, 2_GB
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace cysokl {

inline namespace primitives {

using i8 = std::int8_t;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;

using u8 = std::uint8_t;
using u16 = std::uint16_t;
using u32 = std::uint32_t;
using u64 = std::uint64_t;

using f32 = float;
using f64 = double;

using usize = std::size_t;
using isize = std::ptrdiff_t;
using uptr = std::uintptr_t;
using iptr = std::intptr_t;

using byte = std::byte;

} // namespace primitives

inline namespace literals {

consteval u64 operator""_KB(unsigned long long v) noexcept { return static_cast<u64>(v) * 1024ull; }
consteval u64 operator""_MB(unsigned long long v) noexcept { return static_cast<u64>(v) * 1024ull * 1024ull; }
consteval u64 operator""_GB(unsigned long long v) noexcept {
    return static_cast<u64>(v) * 1024ull * 1024ull * 1024ull;
}

} // namespace literals

// ABI contract: CySokl (and every Cyngine library) relies on these exact sizes.
static_assert(sizeof(i8) == 1 && sizeof(u8) == 1);
static_assert(sizeof(i16) == 2 && sizeof(u16) == 2);
static_assert(sizeof(i32) == 4 && sizeof(u32) == 4);
static_assert(sizeof(i64) == 8 && sizeof(u64) == 8);
static_assert(sizeof(f32) == 4 && sizeof(f64) == 8);
static_assert(std::numeric_limits<f32>::is_iec559, "CySokl requires IEEE-754 binary32 floats");
static_assert(std::numeric_limits<f64>::is_iec559, "CySokl requires IEEE-754 binary64 doubles");
static_assert(sizeof(usize) == sizeof(void*) && sizeof(uptr) == sizeof(void*));
static_assert(static_cast<unsigned char>(-1) == 0xFF, "CySokl requires 8-bit bytes");

} // namespace cysokl
