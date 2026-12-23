// CySokl - Bitset.h
// FixedBitset<N> (constexpr, inline words) and DynamicBitset (resizable, SBO for <= 128 bits;
// BasicDynamicBitset<A> selects the allocator policy), with fast set-bit iteration through
// count-trailing-zeros:
//
//   for (usize i : bits.setBits()) { ... }       // visits only the set bits, ~1 cycle each
//   usize slot = bits.findFirstClear();          // free-slot search for allocators
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/containers/Span.h"
#include "cysokl/containers/SmallVector.h"
#include "cysokl/diag/Assert.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/types/BitFlags.h"
#include "cysokl/types/Primitives.h"

#include <array>
#include <iterator>
#include <utility>

namespace cysokl {

namespace detail::bits {

inline constexpr usize kWordBits = 64;

/// Words needed for `bits` bits. Rounds up without an addition that could wrap around.
[[nodiscard]] constexpr usize wordCount(usize bits) noexcept {
    return bits / kWordBits + (bits % kWordBits != 0 ? 1u : 0u);
}

/// Mask of the valid bits in the last word (all ones when bits is a multiple of 64).
[[nodiscard]] constexpr u64 tailMask(usize bits) noexcept {
    const usize rem = bits % kWordBits;
    return rem == 0 ? ~u64{0} : ((u64{1} << rem) - 1u);
}

[[nodiscard]] constexpr usize count(const u64* words, usize n) noexcept {
    usize total = 0;
    for (usize i = 0; i < n; ++i) {
        total += popcount(words[i]);
    }
    return total;
}

/// Index of the first set bit >= from, or kNpos.
[[nodiscard]] constexpr usize findNextSet(const u64* words, usize nWords, usize nBits, usize from) noexcept {
    if (from >= nBits) {
        return kNpos;
    }
    usize w = from / kWordBits;
    u64 word = words[w] & (~u64{0} << (from % kWordBits));
    while (true) {
        if (word != 0) {
            const usize index = w * kWordBits + countTrailingZeros(word);
            return index < nBits ? index : kNpos;
        }
        if (++w >= nWords) {
            return kNpos;
        }
        word = words[w];
    }
}

/// Index of the first clear bit >= from, or kNpos.
[[nodiscard]] constexpr usize findNextClear(const u64* words, usize nWords, usize nBits, usize from) noexcept {
    if (from >= nBits) {
        return kNpos;
    }
    usize w = from / kWordBits;
    u64 word = ~words[w] & (~u64{0} << (from % kWordBits));
    while (true) {
        if (word != 0) {
            const usize index = w * kWordBits + countTrailingZeros(word);
            return index < nBits ? index : kNpos;
        }
        if (++w >= nWords) {
            return kNpos;
        }
        word = ~words[w];
    }
}

/// Forward iterator over the indices of set bits.
class SetBitIterator {
public:
    using iterator_category = std::forward_iterator_tag;
    using value_type = usize;
    using difference_type = isize;
    using reference = usize;
    using pointer = void;

    constexpr SetBitIterator() noexcept = default;
    constexpr SetBitIterator(const u64* words, usize nWords, usize nBits) noexcept
        : words_(words), nWords_(nWords), nBits_(nBits) {
        current_ = nWords_ > 0 ? words_[0] : 0;
        advanceToSet();
    }

    [[nodiscard]] constexpr usize operator*() const noexcept { return index_; }
    constexpr SetBitIterator& operator++() noexcept {
        current_ &= current_ - 1; // clear lowest set bit
        advanceToSet();
        return *this;
    }
    constexpr SetBitIterator operator++(int) noexcept {
        SetBitIterator copy = *this;
        ++*this;
        return copy;
    }
    friend constexpr bool operator==(const SetBitIterator& a, const SetBitIterator& b) noexcept {
        return a.index_ == b.index_;
    }

private:
    constexpr void advanceToSet() noexcept {
        while (current_ == 0) {
            if (++wordIndex_ >= nWords_) {
                index_ = kNpos;
                return;
            }
            current_ = words_[wordIndex_];
        }
        const usize index = wordIndex_ * kWordBits + countTrailingZeros(current_);
        index_ = index < nBits_ ? index : kNpos;
    }

    const u64* words_ = nullptr;
    usize nWords_ = 0;
    usize nBits_ = 0;
    usize wordIndex_ = 0;
    u64 current_ = 0;
    usize index_ = kNpos;
};

struct SetBitRange {
    SetBitIterator first;
    [[nodiscard]] constexpr SetBitIterator begin() const noexcept { return first; }
    [[nodiscard]] constexpr SetBitIterator end() const noexcept { return SetBitIterator(); }
};

} // namespace detail::bits

// ===================================================================================================
// FixedBitset<N>
// ===================================================================================================
template <usize N>
class FixedBitset {
public:
    static constexpr usize kBits = N;
    static constexpr usize kWords = detail::bits::wordCount(N) > 0 ? detail::bits::wordCount(N) : 1;

    constexpr FixedBitset() noexcept = default;

    [[nodiscard]] static constexpr usize size() noexcept { return N; }

    [[nodiscard]] constexpr bool test(usize i) const noexcept {
        CY_ASSERT_MSG(i < N, "FixedBitset index %zu out of range (%zu bits)", i, N);
        return ((words_[i / 64] >> (i % 64)) & 1u) != 0;
    }
    [[nodiscard]] constexpr bool operator[](usize i) const noexcept { return test(i); }

    constexpr FixedBitset& set(usize i) noexcept {
        CY_ASSERT_MSG(i < N, "FixedBitset index %zu out of range (%zu bits)", i, N);
        words_[i / 64] |= u64{1} << (i % 64);
        return *this;
    }
    constexpr FixedBitset& set(usize i, bool value) noexcept { return value ? set(i) : reset(i); }
    constexpr FixedBitset& reset(usize i) noexcept {
        CY_ASSERT_MSG(i < N, "FixedBitset index %zu out of range (%zu bits)", i, N);
        words_[i / 64] &= ~(u64{1} << (i % 64));
        return *this;
    }
    constexpr FixedBitset& flip(usize i) noexcept {
        CY_ASSERT_MSG(i < N, "FixedBitset index %zu out of range (%zu bits)", i, N);
        words_[i / 64] ^= u64{1} << (i % 64);
        return *this;
    }

    constexpr FixedBitset& setAll() noexcept {
        for (u64& w : words_) {
            w = ~u64{0};
        }
        trimTail();
        return *this;
    }
    constexpr FixedBitset& resetAll() noexcept {
        for (u64& w : words_) {
            w = 0;
        }
        return *this;
    }
    constexpr FixedBitset& flipAll() noexcept {
        for (u64& w : words_) {
            w = ~w;
        }
        trimTail();
        return *this;
    }

    [[nodiscard]] constexpr usize count() const noexcept { return detail::bits::count(words_.data(), kWords); }
    [[nodiscard]] constexpr bool any() const noexcept {
        for (const u64 w : words_) {
            if (w != 0) {
                return true;
            }
        }
        return false;
    }
    [[nodiscard]] constexpr bool none() const noexcept { return !any(); }
    [[nodiscard]] constexpr bool all() const noexcept { return count() == N; }

    [[nodiscard]] constexpr usize findFirstSet() const noexcept { return findNextSet(0); }
    [[nodiscard]] constexpr usize findNextSet(usize from) const noexcept {
        return detail::bits::findNextSet(words_.data(), kWords, N, from);
    }
    [[nodiscard]] constexpr usize findFirstClear() const noexcept { return findNextClear(0); }
    [[nodiscard]] constexpr usize findNextClear(usize from) const noexcept {
        return detail::bits::findNextClear(words_.data(), kWords, N, from);
    }

    /// Range over the indices of the set bits, in increasing order.
    [[nodiscard]] constexpr detail::bits::SetBitRange setBits() const noexcept {
        return {detail::bits::SetBitIterator(words_.data(), kWords, N)};
    }

    template <typename F>
    constexpr void forEachSetBit(F&& fn) const {
        for (usize w = 0; w < kWords; ++w) {
            u64 word = words_[w];
            while (word != 0) {
                fn(w * 64 + countTrailingZeros(word));
                word &= word - 1;
            }
        }
    }

    [[nodiscard]] constexpr const std::array<u64, kWords>& words() const noexcept { return words_; }

    constexpr FixedBitset& operator&=(const FixedBitset& o) noexcept {
        for (usize i = 0; i < kWords; ++i) {
            words_[i] &= o.words_[i];
        }
        return *this;
    }
    constexpr FixedBitset& operator|=(const FixedBitset& o) noexcept {
        for (usize i = 0; i < kWords; ++i) {
            words_[i] |= o.words_[i];
        }
        return *this;
    }
    constexpr FixedBitset& operator^=(const FixedBitset& o) noexcept {
        for (usize i = 0; i < kWords; ++i) {
            words_[i] ^= o.words_[i];
        }
        return *this;
    }
    [[nodiscard]] friend constexpr FixedBitset operator&(FixedBitset a, const FixedBitset& b) noexcept { return a &= b; }
    [[nodiscard]] friend constexpr FixedBitset operator|(FixedBitset a, const FixedBitset& b) noexcept { return a |= b; }
    [[nodiscard]] friend constexpr FixedBitset operator^(FixedBitset a, const FixedBitset& b) noexcept { return a ^= b; }
    [[nodiscard]] friend constexpr FixedBitset operator~(FixedBitset a) noexcept { return a.flipAll(); }
    friend constexpr bool operator==(const FixedBitset&, const FixedBitset&) noexcept = default;

private:
    constexpr void trimTail() noexcept {
        if constexpr (N % 64 != 0) {
            words_[kWords - 1] &= detail::bits::tailMask(N);
        } else if constexpr (N == 0) {
            words_[0] = 0;
        }
    }

    std::array<u64, kWords> words_{};
};

// ===================================================================================================
// DynamicBitset
// ===================================================================================================
template <ContainerAllocator A = GlobalAllocator>
class BasicDynamicBitset {
    using DynamicBitset = BasicDynamicBitset; // keeps the member signatures below readable

public:
    using allocator_type = A;

    BasicDynamicBitset() noexcept = default;
    explicit BasicDynamicBitset(const A& allocator) noexcept : words_(allocator) {}
    explicit BasicDynamicBitset(usize bits, bool value = false, const A& allocator = A()) : words_(allocator) {
        resize(bits, value);
    }

    BasicDynamicBitset(const DynamicBitset&) = default;
    DynamicBitset& operator=(const DynamicBitset&) = default;
    /// Takes the bits and the allocator; `other` is left empty and can be used again.
    BasicDynamicBitset(DynamicBitset&& other) noexcept
        : words_(std::move(other.words_)), bits_(std::exchange(other.bits_, 0)) {}
    DynamicBitset& operator=(DynamicBitset&& other) noexcept {
        if (this != &other) {
            words_ = std::move(other.words_);
            bits_ = std::exchange(other.bits_, 0);
        }
        return *this;
    }
    ~BasicDynamicBitset() = default;

    [[nodiscard]] usize size() const noexcept { return bits_; }
    [[nodiscard]] bool empty() const noexcept { return bits_ == 0; }
    [[nodiscard]] usize wordCount() const noexcept { return words_.size(); }

    /// New bits take `value`.
    void resize(usize bits, bool value = false) {
        if (value && bits_ % 64 != 0 && bits > bits_) {
            words_.back() |= ~detail::bits::tailMask(bits_); // fill the old partial word
        }
        words_.resize(detail::bits::wordCount(bits), value ? ~u64{0} : u64{0});
        bits_ = bits;
        trimTail();
    }

    void pushBack(bool value) {
        resize(bits_ + 1, false);
        set(bits_ - 1, value);
    }

    void clear() noexcept {
        words_.clear();
        bits_ = 0;
    }

    [[nodiscard]] bool test(usize i) const noexcept {
        CY_ASSERT_MSG(i < bits_, "DynamicBitset index %zu out of range (%zu bits)", i, bits_);
        return ((words_[i / 64] >> (i % 64)) & 1u) != 0;
    }
    [[nodiscard]] bool operator[](usize i) const noexcept { return test(i); }

    DynamicBitset& set(usize i) noexcept {
        CY_ASSERT_MSG(i < bits_, "DynamicBitset index %zu out of range (%zu bits)", i, bits_);
        words_[i / 64] |= u64{1} << (i % 64);
        return *this;
    }
    DynamicBitset& set(usize i, bool value) noexcept { return value ? set(i) : reset(i); }
    DynamicBitset& reset(usize i) noexcept {
        CY_ASSERT_MSG(i < bits_, "DynamicBitset index %zu out of range (%zu bits)", i, bits_);
        words_[i / 64] &= ~(u64{1} << (i % 64));
        return *this;
    }
    DynamicBitset& flip(usize i) noexcept {
        CY_ASSERT_MSG(i < bits_, "DynamicBitset index %zu out of range (%zu bits)", i, bits_);
        words_[i / 64] ^= u64{1} << (i % 64);
        return *this;
    }
    DynamicBitset& setAll() noexcept {
        for (u64& w : words_) {
            w = ~u64{0};
        }
        trimTail();
        return *this;
    }
    DynamicBitset& resetAll() noexcept {
        for (u64& w : words_) {
            w = 0;
        }
        return *this;
    }
    DynamicBitset& flipAll() noexcept {
        for (u64& w : words_) {
            w = ~w;
        }
        trimTail();
        return *this;
    }

    [[nodiscard]] usize count() const noexcept { return detail::bits::count(words_.data(), words_.size()); }
    [[nodiscard]] bool any() const noexcept {
        for (const u64 w : words_) {
            if (w != 0) {
                return true;
            }
        }
        return false;
    }
    [[nodiscard]] bool none() const noexcept { return !any(); }
    [[nodiscard]] bool all() const noexcept { return count() == bits_; }

    [[nodiscard]] usize findFirstSet() const noexcept { return findNextSet(0); }
    [[nodiscard]] usize findNextSet(usize from) const noexcept {
        return detail::bits::findNextSet(words_.data(), words_.size(), bits_, from);
    }
    [[nodiscard]] usize findFirstClear() const noexcept { return findNextClear(0); }
    [[nodiscard]] usize findNextClear(usize from) const noexcept {
        return detail::bits::findNextClear(words_.data(), words_.size(), bits_, from);
    }

    [[nodiscard]] detail::bits::SetBitRange setBits() const noexcept {
        return {detail::bits::SetBitIterator(words_.data(), words_.size(), bits_)};
    }

    template <typename F>
    void forEachSetBit(F&& fn) const {
        for (usize w = 0; w < words_.size(); ++w) {
            u64 word = words_[w];
            while (word != 0) {
                fn(w * 64 + countTrailingZeros(word));
                word &= word - 1;
            }
        }
    }

    [[nodiscard]] Span<const u64> words() const noexcept { return Span<const u64>(words_.data(), words_.size()); }

    /// Binary operations require equal sizes (asserted).
    DynamicBitset& operator&=(const DynamicBitset& o) noexcept {
        CY_ASSERT_MSG(bits_ == o.bits_, "DynamicBitset size mismatch");
        for (usize i = 0; i < words_.size() && i < o.words_.size(); ++i) {
            words_[i] &= o.words_[i];
        }
        return *this;
    }
    DynamicBitset& operator|=(const DynamicBitset& o) noexcept {
        CY_ASSERT_MSG(bits_ == o.bits_, "DynamicBitset size mismatch");
        for (usize i = 0; i < words_.size() && i < o.words_.size(); ++i) {
            words_[i] |= o.words_[i];
        }
        return *this;
    }
    DynamicBitset& operator^=(const DynamicBitset& o) noexcept {
        CY_ASSERT_MSG(bits_ == o.bits_, "DynamicBitset size mismatch");
        for (usize i = 0; i < words_.size() && i < o.words_.size(); ++i) {
            words_[i] ^= o.words_[i];
        }
        return *this;
    }
    [[nodiscard]] friend DynamicBitset operator&(DynamicBitset a, const DynamicBitset& b) { return a &= b; }
    [[nodiscard]] friend DynamicBitset operator|(DynamicBitset a, const DynamicBitset& b) { return a |= b; }
    [[nodiscard]] friend DynamicBitset operator^(DynamicBitset a, const DynamicBitset& b) { return a ^= b; }
    [[nodiscard]] friend DynamicBitset operator~(DynamicBitset a) { return a.flipAll(); }
    friend bool operator==(const DynamicBitset& a, const DynamicBitset& b) {
        return a.bits_ == b.bits_ && a.words_ == b.words_;
    }

private:
    void trimTail() noexcept {
        if (!words_.empty() && bits_ % 64 != 0) {
            words_.back() &= detail::bits::tailMask(bits_);
        }
    }

    SmallVector<u64, 2, A> words_; // up to 128 bits without heap allocation
    usize bits_ = 0;
};

/// Resizable bitset on the global (hookable) heap.
using DynamicBitset = BasicDynamicBitset<>;

} // namespace cysokl
