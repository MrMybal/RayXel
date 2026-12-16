// CySokl - Handle.h
// Generational handles: an index into a slot array plus a generation counter that detects stale
// handles (use-after-free / ABA) in O(1). Distinct Tag types give distinct, non-interchangeable
// handle types at zero cost.
//
//   struct MeshTag;
//   using MeshHandle = cysokl::GenHandle<MeshTag>;        // 20-bit index, 12-bit generation, 4 bytes
//   using EntityId   = cysokl::GenHandle64<struct EntityTag>; // 32/32 bits, 8 bytes
//
// Layout: generation in the high bits, index in the low bits. Generation 0 is reserved: the raw
// value 0 is always the invalid handle, so zero-initialised memory holds invalid handles.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <compare>
#include <cstddef>
#include <functional>
#include <type_traits>

namespace cysokl {

template <typename Tag, u32 IndexBits = 20, u32 GenerationBits = 32 - IndexBits>
class GenHandle {
    static_assert(IndexBits >= 1 && GenerationBits >= 1, "GenHandle needs at least one index and one generation bit");
    static_assert(IndexBits + GenerationBits <= 64, "GenHandle packs into at most 64 bits");

public:
    using TagType = Tag;
    using Storage = std::conditional_t<(IndexBits + GenerationBits <= 32), u32, u64>;

    static constexpr u32 kIndexBits = IndexBits;
    static constexpr u32 kGenerationBits = GenerationBits;
    static constexpr Storage kMaxIndex = static_cast<Storage>((Storage{1} << (IndexBits - 1)) - 1u + (Storage{1} << (IndexBits - 1)));
    static constexpr Storage kMaxGeneration =
        static_cast<Storage>((Storage{1} << (GenerationBits - 1)) - 1u + (Storage{1} << (GenerationBits - 1)));

    constexpr GenHandle() noexcept = default;

    /// `generation` must be in [1, kMaxGeneration] and `index` in [0, kMaxIndex].
    [[nodiscard]] static constexpr GenHandle make(Storage index, Storage generation) noexcept {
        GenHandle h;
        h.raw_ = static_cast<Storage>((static_cast<Storage>(generation & kMaxGeneration) << IndexBits) |
                                      (index & kMaxIndex));
        return h;
    }

    [[nodiscard]] static constexpr GenHandle fromRaw(Storage raw) noexcept {
        GenHandle h;
        h.raw_ = raw;
        return h;
    }

    [[nodiscard]] static constexpr GenHandle invalid() noexcept { return GenHandle(); }

    [[nodiscard]] constexpr Storage index() const noexcept { return static_cast<Storage>(raw_ & kMaxIndex); }
    [[nodiscard]] constexpr Storage generation() const noexcept {
        return static_cast<Storage>((raw_ >> IndexBits) & kMaxGeneration);
    }
    [[nodiscard]] constexpr Storage raw() const noexcept { return raw_; }
    [[nodiscard]] constexpr bool isValid() const noexcept { return generation() != 0; }
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return isValid(); }

    /// Fibonacci scrambling of the raw value: consecutive indices spread over a whole hash table.
    [[nodiscard]] constexpr u64 hash() const noexcept {
        const u64 x = static_cast<u64>(raw_) * 0x9E3779B97F4A7C15ull;
        return x ^ (x >> 32);
    }

    friend constexpr bool operator==(GenHandle, GenHandle) noexcept = default;
    friend constexpr auto operator<=>(GenHandle a, GenHandle b) noexcept { return a.raw_ <=> b.raw_; }

private:
    Storage raw_ = 0;
};

/// 32-bit index + 32-bit generation (8 bytes): practically never wraps.
template <typename Tag>
using GenHandle64 = GenHandle<Tag, 32, 32>;

static_assert(sizeof(GenHandle<struct CySoklHandleSizeProbe>) == 4);
static_assert(sizeof(GenHandle64<struct CySoklHandleSizeProbe>) == 8);
static_assert(std::is_trivially_copyable_v<GenHandle<struct CySoklHandleSizeProbe>>);

} // namespace cysokl

template <typename Tag, cysokl::u32 I, cysokl::u32 G>
struct std::hash<cysokl::GenHandle<Tag, I, G>> {
    std::size_t operator()(cysokl::GenHandle<Tag, I, G> h) const noexcept {
        return static_cast<std::size_t>(h.hash());
    }
};
