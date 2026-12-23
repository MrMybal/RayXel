// CySokl - String.h
// String: a growable UTF-8 string. Up to 15 bytes live inside the object (no allocation); longer
// text goes to the allocator. Always NUL-terminated.
//
//   String name("Player");
//   name.appendFormat(" #%u", index);
//   log(name.c_str());                       // or name.view() / implicit std::string_view
//
//   BasicString<AllocatorRef> label(frameArena);   // same string on any Allocator
//
// - Same vocabulary as FixedString (assign / append / appendFormat / startsWith / find...), minus
//   truncation: a String grows instead of cutting.
// - Bytes are UTF-8 by convention. Nothing validates them; size() counts bytes, not characters.
// - Hashes like any string (hashOf(String) == hashOf(std::string_view)), so a HashMap<String, V>
//   accepts string_view lookups.
// - Allocator rules of the CySokl containers: copy construction copies the allocator, copy
//   assignment keeps the destination's, move and swap transfer it with the buffer.
// - Out of memory is fatal (CY_PANIC), as in the containers.
// - A String may be passed to its own assign / append / insert: aliasing is handled.
// - The object can be moved with memcpy (it holds no pointer into itself).
//
// Use FixedString for transient text of bounded size, Name for identifiers compared a lot, and
// String for everything whose length is not known in advance.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/diag/Assert.h"
#include "cysokl/memory/Allocator.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/text/Utf.h"
#include "cysokl/types/Primitives.h"

#include <compare>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string_view>
#include <utility>

namespace cysokl {

namespace detail {
[[noreturn]] CY_COLD inline void stringOutOfMemory(usize bytes) noexcept {
    CY_PANIC("cysokl::String: out of memory (%zu bytes requested)", bytes);
}
} // namespace detail

template <ContainerAllocator A = GlobalAllocator>
class BasicString {
public:
    using value_type = char;
    using iterator = char*;
    using const_iterator = const char*;
    using allocator_type = A;

    /// Bytes stored inside the object, terminator excluded.
    static constexpr usize kInlineCapacity = 15;
    static constexpr usize npos = std::string_view::npos;

    // --- construction ------------------------------------------------------------------------
    BasicString() noexcept { resetInline(); }
    explicit BasicString(const A& allocator) noexcept : alloc_(allocator) { resetInline(); }
    BasicString(std::string_view text, const A& allocator = A()) : alloc_(allocator) { // implicit: String s = "x";
        resetInline();
        append(text);
    }
    BasicString(const char* text, const A& allocator = A()) : alloc_(allocator) {
        resetInline();
        append(text != nullptr ? std::string_view(text) : std::string_view());
    }
    /// `count` copies of `fill`.
    BasicString(usize count, char fill, const A& allocator = A()) : alloc_(allocator) {
        resetInline();
        resize(count, fill);
    }

    BasicString(const BasicString& other) : alloc_(other.alloc_) {
        resetInline();
        append(other.view());
    }
    BasicString(BasicString&& other) noexcept : alloc_(other.alloc_) { takeFrom(other); }

    ~BasicString() { release(); }

    /// Copies the text; this string keeps its own allocator.
    BasicString& operator=(const BasicString& other) {
        if (this != &other) {
            assign(other.view());
        }
        return *this;
    }
    /// Takes the buffer and the allocator of `other`.
    BasicString& operator=(BasicString&& other) noexcept {
        if (this != &other) {
            release();
            alloc_ = other.alloc_;
            takeFrom(other);
        }
        return *this;
    }
    BasicString& operator=(std::string_view text) {
        assign(text);
        return *this;
    }
    BasicString& operator=(const char* text) {
        assign(text != nullptr ? std::string_view(text) : std::string_view());
        return *this;
    }

    /// printf-style construction.
    [[nodiscard]] CY_PRINTF_FORMAT(1, 2) static BasicString format(const char* fmt, ...) {
        BasicString result;
        std::va_list args;
        va_start(args, fmt);
        result.appendFormatV(fmt, args);
        va_end(args);
        return result;
    }

    // --- capacity ----------------------------------------------------------------------------
    [[nodiscard]] usize size() const noexcept { return size_; }
    [[nodiscard]] usize length() const noexcept { return size_; }
    [[nodiscard]] usize capacity() const noexcept { return capacity_; }
    [[nodiscard]] bool empty() const noexcept { return size_ == 0; }
    /// True while the text lives inside the object: nothing was allocated.
    [[nodiscard]] bool isInline() const noexcept { return capacity_ == kInlineCapacity; }
    [[nodiscard]] const A& allocator() const noexcept { return alloc_; }

    /// Makes room for `newCapacity` bytes without changing the text.
    void reserve(usize newCapacity) {
        if (newCapacity > capacity_) {
            reallocate(newCapacity);
        }
    }

    /// Gives back the unused room. A text of 15 bytes or less returns inside the object.
    void shrinkToFit() {
        if (isInline() || size_ == capacity_) {
            return;
        }
        if (size_ <= kInlineCapacity) {
            char* heap = storage_.heap;
            const usize heapCapacity = capacity_;
            std::memcpy(storage_.inlineData, heap, size_ + 1);
            capacity_ = kInlineCapacity;
            alloc_.deallocate(heap, heapCapacity + 1, alignof(char));
        } else {
            reallocate(size_);
        }
    }

    // --- access ------------------------------------------------------------------------------
    [[nodiscard]] const char* c_str() const noexcept { return data(); }
    [[nodiscard]] const char* data() const noexcept { return isInline() ? storage_.inlineData : storage_.heap; }
    [[nodiscard]] char* data() noexcept { return isInline() ? storage_.inlineData : storage_.heap; }
    [[nodiscard]] std::string_view view() const noexcept { return std::string_view(data(), size_); }
    operator std::string_view() const noexcept { return view(); } // implicit by design

    [[nodiscard]] char operator[](usize i) const noexcept {
        CY_ASSERT_MSG(i < size_, "String index %zu out of range (size %zu)", i, size_);
        return data()[i];
    }
    [[nodiscard]] char& operator[](usize i) noexcept {
        CY_ASSERT_MSG(i < size_, "String index %zu out of range (size %zu)", i, size_);
        return data()[i];
    }
    [[nodiscard]] char front() const noexcept { return (*this)[0]; }
    [[nodiscard]] char back() const noexcept { return (*this)[size_ - 1u]; }

    [[nodiscard]] iterator begin() noexcept { return data(); }
    [[nodiscard]] iterator end() noexcept { return data() + size_; }
    [[nodiscard]] const_iterator begin() const noexcept { return data(); }
    [[nodiscard]] const_iterator end() const noexcept { return data() + size_; }

    /// The `count` bytes from `position` (fewer when the text ends first). Empty past the end.
    [[nodiscard]] std::string_view substr(usize position, usize count = npos) const noexcept {
        return position >= size_ ? std::string_view() : view().substr(position, count);
    }

    // --- modifiers ---------------------------------------------------------------------------
    /// Empties the text and keeps the buffer.
    void clear() noexcept { setSize(0); }

    void assign(std::string_view text) {
        if (text.empty()) {
            // The terminator too: appending nothing writes none, and c_str() must not show the old
            // text. Tested first: after pointsInside() has compared a null pointer, GCC assumes
            // data() may be null and reports the terminator written there (-Wnull-dereference).
            clear();
            return;
        }
        if (pointsInside(text.data())) {
            // A part of this very string: it already fits, slide it to the front. The length is
            // bounded by what follows the offset, which also shows GCC that the copy stays inside
            // the buffer (it otherwise reports an overflow of the inline storage).
            char* const first = data();
            const usize offset = static_cast<usize>(text.data() - first);
            const usize count = text.size() < size_ - offset ? text.size() : size_ - offset;
            std::memmove(first, first + offset, count);
            setSize(count);
            return;
        }
        size_ = 0;
        append(text);
    }

    void append(std::string_view text) {
        const char* source = text.data();
        const usize count = text.size();
        if (count == 0) {
            return;
        }
        char* base = data();
        if (count > capacity_ - size_) {
            // The source may be this string: growing moves the buffer under it.
            const bool aliased = pointsInside(source);
            const usize offset = aliased ? static_cast<usize>(source - base) : 0;
            base = grow(checkedSum(size_, count));
            if (aliased) {
                source = base + offset;
            }
        }
        std::memmove(base + size_, source, count);
        terminate(base, size_ + count);
    }

    void append(char c) {
        char* const base = size_ == capacity_ ? grow(checkedSum(size_, 1)) : data();
        base[size_] = c;
        terminate(base, size_ + 1u);
    }

    /// Appends `count` copies of `fill`.
    void append(usize count, char fill) { resize(checkedSum(size_, count), fill); }

    /// Appends a code point encoded as UTF-8.
    void appendCodePoint(char32_t cp) {
        char units[4] = {};
        append(std::string_view(units, encodeUtf8(cp, units)));
    }

    /// Appends formatted text. False only when the format itself is invalid (nothing is appended).
    CY_PRINTF_FORMAT(2, 3) bool appendFormat(const char* fmt, ...) {
        std::va_list args;
        va_start(args, fmt);
        const bool ok = appendFormatV(fmt, args);
        va_end(args);
        return ok;
    }

    CY_PRINTF_FORMAT(2, 0) bool appendFormatV(const char* fmt, std::va_list args) {
        std::va_list again;
        va_copy(again, args);
        const usize room = capacity_ - size_;
        char* base = data();
        // An argument may point into this very string ("%s" of its own c_str()), so the text and
        // its terminator are never written over while the output is produced. The first attempt
        // writes one byte further, into the `room` bytes that follow the terminator, and is slid
        // into place when it fits. vsnprintf returns the length the whole output needs.
        const int needed = std::vsnprintf(base + size_ + 1, room, fmt, args);
        if (needed < 0) {
            va_end(again);
            return false;
        }
        const auto wanted = static_cast<usize>(needed);
        if (wanted < room) {
            std::memmove(base + size_, base + size_ + 1, wanted);
        } else if (wanted != 0) {
            // It does not fit: it is formatted into the new block while the old one, which the
            // arguments may still point into, is alive. Then they swap.
            const usize minimum = checkedSum(size_, wanted);
            const usize doubled = capacity_ > (static_cast<usize>(-1) - 1) / 2 ? minimum : capacity_ * 2;
            const usize newCapacity = doubled > minimum ? doubled : minimum;
            auto* fresh = static_cast<char*>(alloc_.allocate(newCapacity + 1, alignof(char)));
            if (fresh == nullptr) {
                detail::stringOutOfMemory(newCapacity + 1);
            }
            std::memcpy(fresh, base, size_);
            std::vsnprintf(fresh + size_, wanted + 1, fmt, again);
            release();
            storage_.heap = fresh;
            capacity_ = newCapacity;
            base = fresh;
        }
        va_end(again);
        terminate(base, size_ + wanted);
        return true;
    }

    BasicString& operator+=(std::string_view text) {
        append(text);
        return *this;
    }
    BasicString& operator+=(char c) {
        append(c);
        return *this;
    }

    /// Inserts `text` before the byte at `position` (position <= size()).
    void insert(usize position, std::string_view text) {
        CY_ASSERT_MSG(position <= size_, "String::insert position %zu past the end (size %zu)", position, size_);
        if (position > size_) {
            position = size_;
        }
        if (text.empty()) {
            return;
        }
        if (pointsInside(text.data())) {
            // Inserting a part of this string into itself: work from a copy of that part.
            const BasicString copy(text, alloc_);
            insert(position, copy.view());
            return;
        }
        const usize count = text.size();
        char* const base = count > capacity_ - size_ ? grow(checkedSum(size_, count)) : data();
        std::memmove(base + position + count, base + position, size_ - position);
        std::memcpy(base + position, text.data(), count);
        terminate(base, size_ + count);
    }

    /// Removes `count` bytes from `position` (fewer when the text ends first).
    void erase(usize position, usize count = npos) noexcept {
        if (position >= size_) {
            return;
        }
        const usize removed = count < size_ - position ? count : size_ - position;
        char* base = data();
        std::memmove(base + position, base + position + removed, size_ - position - removed);
        setSize(size_ - removed);
    }

    /// Sets the length to `count`: cuts, or pads with `fill`.
    void resize(usize count, char fill = '\0') {
        if (count > size_) {
            char* const base = count > capacity_ ? grow(count) : data();
            std::memset(base + size_, fill, count - size_);
            terminate(base, count);
            return;
        }
        setSize(count);
    }

    /// Shrinks to `count` bytes (no-op when already shorter). Does not check UTF-8 boundaries.
    void truncate(usize count) noexcept {
        if (count < size_) {
            setSize(count);
        }
    }

    void popBack() noexcept {
        CY_ASSERT_MSG(size_ > 0, "String::popBack on an empty string");
        if (size_ > 0) {
            setSize(size_ - 1u);
        }
    }

    /// After writing through data(): sets the length (count <= capacity()) and terminates.
    void setLength(usize count) noexcept {
        CY_ASSERT_MSG(count <= capacity_, "String::setLength %zu exceeds the capacity %zu", count, capacity_);
        setSize(count < capacity_ ? count : capacity_);
    }

    void swap(BasicString& other) noexcept {
        if (this != &other) {
            BasicString moved(std::move(other));
            other = std::move(*this);
            *this = std::move(moved);
        }
    }
    friend void swap(BasicString& a, BasicString& b) noexcept { a.swap(b); }

    // --- comparison --------------------------------------------------------------------------
    [[nodiscard]] bool startsWith(std::string_view prefix) const noexcept { return view().starts_with(prefix); }
    [[nodiscard]] bool endsWith(std::string_view suffix) const noexcept { return view().ends_with(suffix); }
    [[nodiscard]] usize find(std::string_view needle, usize from = 0) const noexcept {
        return view().find(needle, from);
    }
    [[nodiscard]] usize find(char needle, usize from = 0) const noexcept { return view().find(needle, from); }
    [[nodiscard]] usize rfind(char needle) const noexcept { return view().rfind(needle); }
    [[nodiscard]] bool contains(std::string_view needle) const noexcept { return view().find(needle) != npos; }

    friend bool operator==(const BasicString& a, const BasicString& b) noexcept { return a.view() == b.view(); }
    template <ContainerAllocator B>
    friend bool operator==(const BasicString& a, const BasicString<B>& b) noexcept {
        return a.view() == b.view();
    }
    friend bool operator==(const BasicString& a, std::string_view b) noexcept { return a.view() == b; }
    friend bool operator==(const BasicString& a, const char* b) noexcept {
        return a.view() == (b != nullptr ? std::string_view(b) : std::string_view());
    }
    friend std::strong_ordering operator<=>(const BasicString& a, const BasicString& b) noexcept {
        return a.view() <=> b.view();
    }

private:
    union Storage {
        char inlineData[kInlineCapacity + 1];
        char* heap;
    };

    void resetInline() noexcept {
        storage_.inlineData[0] = '\0';
        size_ = 0;
        capacity_ = kInlineCapacity;
    }

    void setSize(usize count) noexcept { terminate(data(), count); }

    /// Sets the length and writes the terminator into `base`, the current buffer. Paths that grow
    /// pass the block grow() returned: GCC then never assumes the text is still inside the object
    /// (it otherwise reports writes past the inline storage at -O3).
    void terminate(char* base, usize count) noexcept {
        size_ = count;
        base[count] = '\0';
    }

    /// True when `pointer` addresses a byte of this string's text.
    [[nodiscard]] bool pointsInside(const char* pointer) const noexcept {
        const char* first = data();
        return pointer != nullptr && !std::less<const char*>()(pointer, first) &&
               std::less<const char*>()(pointer, first + size_);
    }

    [[nodiscard]] static usize checkedSum(usize a, usize b) noexcept {
        if (b > static_cast<usize>(-1) - 1 - a) {
            detail::stringOutOfMemory(static_cast<usize>(-1));
        }
        return a + b;
    }

    /// Grows to hold at least `minimum` bytes and returns the new buffer; doubling keeps repeated
    /// appends linear.
    char* grow(usize minimum) {
        const usize doubled = capacity_ > (static_cast<usize>(-1) - 1) / 2 ? minimum : capacity_ * 2;
        return reallocate(doubled > minimum ? doubled : minimum);
    }

    /// Moves the text to a heap block of exactly `newCapacity` bytes (plus the terminator) and
    /// returns it.
    char* reallocate(usize newCapacity) {
        auto* fresh = static_cast<char*>(alloc_.allocate(newCapacity + 1, alignof(char)));
        if (fresh == nullptr) {
            detail::stringOutOfMemory(newCapacity + 1);
        }
        std::memcpy(fresh, data(), size_ + 1);
        release();
        storage_.heap = fresh;
        capacity_ = newCapacity;
        return fresh;
    }

    void release() noexcept {
        if (!isInline()) {
            alloc_.deallocate(storage_.heap, capacity_ + 1, alignof(char));
        }
    }

    /// Takes the content of `other` and leaves it empty. This string must hold no heap block.
    void takeFrom(BasicString& other) noexcept {
        storage_ = other.storage_;
        size_ = other.size_;
        capacity_ = other.capacity_;
        other.resetInline();
    }

    Storage storage_;
    usize size_;
    usize capacity_;
    CY_NO_UNIQUE_ADDRESS A alloc_{};
};

/// The string of the engine, on the global heap.
using String = BasicString<GlobalAllocator>;

static_assert(sizeof(String) == 32);

} // namespace cysokl
