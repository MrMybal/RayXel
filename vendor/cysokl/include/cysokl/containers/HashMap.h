// CySokl - HashMap.h
// HashMap<K, V> and HashSet<K>: flat open-addressing hash tables.
//
//   HashMap<Name, MaterialHandle> materials;
//   materials.insert(Name("Rock"), rock);
//   if (MaterialHandle* m = materials.find(Name("Rock"))) { ... }
//   for (auto [name, handle] : materials) { ... }        // `handle` is a reference into the map
//
// Design
// - One allocation holds the entries and one control byte per slot (0 = empty, otherwise
//   0x80 | 7 hash bits): a probe compares a byte before it ever touches a key.
// - Linear probing, load factor <= 3/4, capacity always a power of two (first allocation: 8).
// - Erasing shifts the following entries back: no tombstone, lookups never degrade after churn.
// - Every user hash goes through hashMix64, so weak hashes (identity for integers, sequential
//   ids) are safe.
// - Memory comes from the allocator policy `A` (memory/Allocator.h); out of memory is fatal.
//
// Rules
// - Pointers, references and iterators are invalidated by any insertion that grows the table and
//   by any erase. Do not keep them across such calls.
// - Entries must be nothrow move constructible (they are relocated when the table grows).
// - Lookups are heterogeneous for class-type keys: any type the hasher and the equality accept
//   works without building a K (find("literal") or find(string_view) on a
//   HashMap<std::string, V>). Arithmetic keys take a K: other number types convert at the call
//   site, where the compiler can warn about a sign or width mismatch.
// - Iteration order is unspecified and changes when the table grows. It is the same in every run
//   for the same operations on keys whose hash is (not Name or pointers).
// - Call reserve() with the total before inserting the entries of one large table into another
//   that already has some: at equal capacities both share one order, and the keys pile up.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/diag/Trace.h"

#include "cysokl/containers/Span.h"
#include "cysokl/diag/Assert.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/memory/Allocator.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <cstring>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>

namespace cysokl {

namespace detail {

[[noreturn]] CY_COLD inline void hashTableOutOfMemory(usize slots) noexcept {
    CY_PANIC("cysokl hash table: out of memory (%zu slots requested)", slots);
}
[[noreturn]] CY_COLD inline void hashTableKeyNotFound() noexcept { CY_PANIC("cysokl HashMap::at: key not found"); }

/// A key type `Q` usable for lookups in a table keyed by `K`.
template <typename Q, typename K, typename H, typename E>
concept LookupKey = requires(const H& hasher, const E& equal, const Q& query, const K& key) {
    { hasher(query) } -> std::convertible_to<u64>;
    { equal(key, query) } -> std::convertible_to<bool>;
};

/// A lookup key of another type than K, used as is (no K is built). Not offered for arithmetic
/// keys, where mixing number types would silently compare values of different signedness.
template <typename Q, typename K, typename H, typename E>
concept HeterogeneousKey = LookupKey<Q, K, H, E> && !std::same_as<Q, K> && !std::is_arithmetic_v<K>;

/// Storage and algorithms shared by HashMap and HashSet. `Entry` is what a slot stores and
/// `KeyOf` extracts its key.
template <typename Entry, typename KeyOf, typename H, typename E, ContainerAllocator A>
class HashTable {
    static_assert(std::is_nothrow_move_constructible_v<Entry> && std::is_nothrow_destructible_v<Entry>,
                  "cysokl hash containers require nothrow move constructible and destructible entries");

public:
    static constexpr usize kMinCapacity = 8;

    struct InsertPosition {
        usize index;
        bool inserted;
    };

    HashTable() noexcept = default;
    explicit HashTable(const A& allocator) noexcept : alloc_(allocator) {}

    HashTable(const HashTable& other) : HashTable(other, other.alloc_) {}
    // Delegates first so that the destructor runs (and frees the block) if a copy throws.
    HashTable(const HashTable& other, const A& allocator) : HashTable(allocator, other.hasher_, other.equal_) {
        copyFrom(other);
    }

    /// Steals the block together with the allocator.
    HashTable(HashTable&& other) noexcept
        : entries_(std::exchange(other.entries_, nullptr)), tags_(std::exchange(other.tags_, nullptr)),
          capacity_(std::exchange(other.capacity_, 0)), size_(std::exchange(other.size_, 0)), hasher_(other.hasher_),
          equal_(other.equal_), alloc_(other.alloc_) {}

    /// Keeps this table's allocator.
    HashTable& operator=(const HashTable& other) {
        if (this != &other) {
            clear();
            copyFrom(other);
        }
        return *this;
    }

    HashTable& operator=(HashTable&& other) noexcept {
        if (this != &other) {
            HashTable moved(std::move(other));
            swap(moved);
        }
        return *this;
    }

    ~HashTable() {
        clear();
        releaseBlock(entries_, capacity_);
    }

    /// Swaps the contents and the allocators (hasher and equality objects stay in place: they
    /// are expected to be stateless or interchangeable).
    void swap(HashTable& other) noexcept {
        std::swap(entries_, other.entries_);
        std::swap(tags_, other.tags_);
        std::swap(capacity_, other.capacity_);
        std::swap(size_, other.size_);
        std::swap(alloc_, other.alloc_);
    }

    [[nodiscard]] usize size() const noexcept { return size_; }
    [[nodiscard]] usize capacity() const noexcept { return capacity_; }
    [[nodiscard]] const A& allocator() const noexcept { return alloc_; }

    [[nodiscard]] bool occupied(usize index) const noexcept { return tags_[index] != 0; }
    [[nodiscard]] Entry& entry(usize index) noexcept { return entries_[index]; }
    [[nodiscard]] const Entry& entry(usize index) const noexcept { return entries_[index]; }

    /// First occupied slot at or after `from`; capacity() when there is none.
    [[nodiscard]] usize nextOccupied(usize from) const noexcept {
        while (from < capacity_ && tags_[from] == 0) {
            ++from;
        }
        return from;
    }

    /// Slot holding `key`, or kNpos.
    template <typename Q>
    [[nodiscard]] usize find(const Q& key) const {
        if (size_ == 0) {
            return kNpos;
        }
        const u64 hash = hashKey(key);
        const u8 tag = tagOf(hash);
        const usize mask = capacity_ - 1;
        for (usize i = homeSlot(hash);; i = (i + 1) & mask) {
            const u8 slotTag = tags_[i];
            if (slotTag == tag && equal_(KeyOf()(entries_[i]), key)) {
                return i;
            }
            if (slotTag == 0) {
                return kNpos;
            }
        }
    }

    /// Finds `key` or constructs Entry(args...) for it.
    template <typename Q, typename... Args>
    InsertPosition emplace(const Q& key, Args&&... args) {
        const u64 hash = hashKey(key);
        const u8 tag = tagOf(hash);
        usize i = 0;
        if (capacity_ != 0) {
            const usize mask = capacity_ - 1;
            for (i = homeSlot(hash);; i = (i + 1) & mask) {
                const u8 slotTag = tags_[i];
                if (slotTag == tag && equal_(KeyOf()(entries_[i]), key)) {
                    return {i, false};
                }
                if (slotTag == 0) {
                    break;
                }
            }
        }
        if (CY_UNLIKELY(size_ >= maxLoad(capacity_))) {
            // `args` may reference an entry of this table: build the new entry before the rehash
            // relocates everything.
            Entry pending(std::forward<Args>(args)...);
            rehash(capacity_ == 0 ? kMinCapacity : grownCapacity());
            i = findEmpty(hash);
            std::construct_at(entries_ + i, std::move(pending));
        } else {
            std::construct_at(entries_ + i, std::forward<Args>(args)...);
        }
        tags_[i] = tag;
        ++size_;
        return {i, true};
    }

    /// Destroys the entry in slot `index` and closes the gap (backward shift).
    void eraseAt(usize index) noexcept {
        const usize mask = capacity_ - 1;
        std::destroy_at(entries_ + index);
        usize hole = index;
        for (usize j = (hole + 1) & mask; tags_[j] != 0; j = (j + 1) & mask) {
            const usize home = homeSlot(hashKey(KeyOf()(entries_[j])));
            // The entry in j may fill the hole only if the hole lies on its probe path, that is if
            // j is at least as far from its home slot as it is from the hole.
            if (((j - home) & mask) >= ((j - hole) & mask)) {
                std::construct_at(entries_ + hole, std::move(entries_[j]));
                std::destroy_at(entries_ + j);
                tags_[hole] = tags_[j];
                hole = j;
            }
        }
        tags_[hole] = 0;
        --size_;
    }

    void clear() noexcept {
        if (size_ == 0) {
            return;
        }
        if constexpr (!std::is_trivially_destructible_v<Entry>) {
            for (usize i = 0; i < capacity_; ++i) {
                if (tags_[i] != 0) {
                    std::destroy_at(entries_ + i);
                }
            }
        }
        std::memset(tags_, 0, capacity_);
        size_ = 0;
    }

    /// Makes room for `count` entries without further rehash.
    void reserve(usize count) {
        if (count > maxLoad(capacity_)) {
            usize capacity = capacity_ == 0 ? kMinCapacity : capacity_;
            while (maxLoad(capacity) < count) {
                if (CY_UNLIKELY(capacity > kMaxCapacity / 2)) {
                    hashTableOutOfMemory(count);
                }
                capacity *= 2;
            }
            rehash(capacity);
        }
    }

private:
    static constexpr usize kAlign =
        alignof(Entry) > alignof(std::max_align_t) ? alignof(Entry) : alignof(std::max_align_t);
    static constexpr usize kMaxCapacity = (std::numeric_limits<usize>::max() / 2 + 1) / (sizeof(Entry) + 1);

    HashTable(const A& allocator, const H& hasher, const E& equal) noexcept
        : hasher_(hasher), equal_(equal), alloc_(allocator) {}

    [[nodiscard]] static constexpr usize maxLoad(usize capacity) noexcept { return capacity - capacity / 4; }
    [[nodiscard]] static constexpr u8 tagOf(u64 hash) noexcept { return static_cast<u8>(0x80u | (hash >> 57)); }
    [[nodiscard]] static constexpr usize blockBytes(usize capacity) noexcept { return capacity * (sizeof(Entry) + 1); }

    template <typename Q>
    [[nodiscard]] u64 hashKey(const Q& key) const {
        return hashMix64(static_cast<u64>(hasher_(key)));
    }

    /// Slot where the probe path of `hash` starts. The capacity takes part in it: iterating a table
    /// yields its keys in slot order, and if they had the same order in a table of another size,
    /// inserting them there one by one would pile them up on one side (quadratic). Nothing else
    /// does (no seed, no address): the same operations give the same iteration order in every run.
    [[nodiscard]] usize homeSlot(u64 hash) const noexcept {
        const u64 mixed = hash * (0x9E3779B97F4A7C15ull + capacity_); // odd: keeps every bit of the hash
        return static_cast<usize>(mixed ^ (mixed >> 32)) & (capacity_ - 1);
    }

    [[nodiscard]] usize grownCapacity() const noexcept {
        if (CY_UNLIKELY(capacity_ > kMaxCapacity / 2)) {
            hashTableOutOfMemory(capacity_);
        }
        return capacity_ * 2;
    }

    /// First empty slot on the probe path of `hash` (the table always has one).
    [[nodiscard]] usize findEmpty(u64 hash) const noexcept {
        const usize mask = capacity_ - 1;
        usize i = homeSlot(hash);
        while (tags_[i] != 0) {
            i = (i + 1) & mask;
        }
        return i;
    }

    /// Allocates an empty block of `capacity` slots: [entries][control bytes].
    void allocateBlock(usize capacity) {
        void* block = alloc_.allocate(blockBytes(capacity), kAlign);
        if (CY_UNLIKELY(block == nullptr)) {
            hashTableOutOfMemory(capacity);
        }
        entries_ = static_cast<Entry*>(block);
        tags_ = static_cast<u8*>(block) + capacity * sizeof(Entry);
        std::memset(tags_, 0, capacity);
        capacity_ = capacity;
    }

    void releaseBlock(Entry* entries, usize capacity) const noexcept {
        if (entries != nullptr) {
            alloc_.deallocate(entries, blockBytes(capacity), kAlign);
        }
    }

    void rehash(usize newCapacity) {
        CYSOKL_TRACE_SCOPE("CySokl/HashMap/Rehash");
        Entry* const oldEntries = entries_;
        const u8* const oldTags = tags_;
        const usize oldCapacity = capacity_;
        allocateBlock(newCapacity);
        for (usize i = 0; i < oldCapacity; ++i) {
            if (oldTags[i] != 0) {
                const usize slot = findEmpty(hashKey(KeyOf()(oldEntries[i])));
                std::construct_at(entries_ + slot, std::move(oldEntries[i]));
                std::destroy_at(oldEntries + i);
                tags_[slot] = oldTags[i];
            }
        }
        releaseBlock(oldEntries, oldCapacity);
    }

    /// Precondition: empty. Keys of `other` are unique: no lookup is needed.
    void copyFrom(const HashTable& other) {
        reserve(other.size_);
        for (usize i = 0; i < other.capacity_; ++i) {
            if (other.tags_[i] != 0) {
                const u64 hash = hashKey(KeyOf()(other.entries_[i]));
                const usize slot = findEmpty(hash);
                std::construct_at(entries_ + slot, other.entries_[i]);
                tags_[slot] = tagOf(hash);
                ++size_;
            }
        }
    }

    Entry* entries_ = nullptr;
    u8* tags_ = nullptr;
    usize capacity_ = 0; // 0 or a power of two >= kMinCapacity
    usize size_ = 0;
    CY_NO_UNIQUE_ADDRESS H hasher_{};
    CY_NO_UNIQUE_ADDRESS E equal_{};
    CY_NO_UNIQUE_ADDRESS A alloc_{};
};

/// What a HashMap slot stores. The key is mutable here (entries are relocated by move) but is
/// only ever exposed as const.
template <typename K, typename V>
struct MapSlot {
    K key;
    V value;

    template <typename KeyArg, typename... ValueArgs>
    explicit MapSlot(std::in_place_t, KeyArg&& keyArg, ValueArgs&&... valueArgs)
        : key(std::forward<KeyArg>(keyArg)), value(std::forward<ValueArgs>(valueArgs)...) {}
};

} // namespace detail

/// What iterating a HashMap yields: references to one entry. Copying it copies the references.
template <typename K, typename V>
struct KeyValue {
    const K& key;
    V& value;
};

// ===================================================================================================
// HashMap<K, V>
// ===================================================================================================
template <typename K, typename V, typename H = Hasher, typename E = EqualTo, ContainerAllocator A = GlobalAllocator>
class HashMap {
    using Slot = detail::MapSlot<K, V>;
    struct KeyOfSlot {
        [[nodiscard]] const K& operator()(const Slot& slot) const noexcept { return slot.key; }
    };
    using Table = detail::HashTable<Slot, KeyOfSlot, H, E, A>;

    template <bool Const>
    class Iterator {
        using TablePtr = std::conditional_t<Const, const Table*, Table*>;

    public:
        using iterator_category = std::input_iterator_tag; // operator* returns a proxy
        using iterator_concept = std::forward_iterator_tag;
        using value_type = KeyValue<K, std::conditional_t<Const, const V, V>>;
        using difference_type = isize;
        using reference = value_type;

        /// Keeps the proxy alive for the duration of `it->value`.
        struct Arrow {
            value_type entry;
            [[nodiscard]] const value_type* operator->() const noexcept { return &entry; }
        };
        using pointer = Arrow;

        Iterator() noexcept = default;
        Iterator(TablePtr table, usize index) noexcept : table_(table), index_(index) {}
        template <bool OtherConst>
            requires(Const && !OtherConst)
        Iterator(const Iterator<OtherConst>& other) noexcept : table_(other.table_), index_(other.index_) {}

        [[nodiscard]] reference operator*() const noexcept {
            auto& slot = table_->entry(index_);
            return reference{slot.key, slot.value};
        }
        [[nodiscard]] Arrow operator->() const noexcept { return Arrow{**this}; }

        Iterator& operator++() noexcept {
            index_ = table_->nextOccupied(index_ + 1);
            return *this;
        }
        Iterator operator++(int) noexcept {
            Iterator copy = *this;
            ++*this;
            return copy;
        }
        friend bool operator==(const Iterator& a, const Iterator& b) noexcept { return a.index_ == b.index_; }

    private:
        template <bool>
        friend class Iterator;

        TablePtr table_ = nullptr;
        usize index_ = 0;
    };

public:
    using key_type = K;
    using mapped_type = V;
    using allocator_type = A;
    using iterator = Iterator<false>;
    using const_iterator = Iterator<true>;

    /// `value` refers to the entry found or created; `inserted` tells which.
    struct InsertResult {
        V& value;
        bool inserted;
    };

    HashMap() noexcept = default;
    explicit HashMap(const A& allocator) noexcept : table_(allocator) {}
    explicit HashMap(usize reserveCount, const A& allocator = A()) : table_(allocator) { table_.reserve(reserveCount); }
    HashMap(std::initializer_list<std::pair<K, V>> init, const A& allocator = A()) : table_(allocator) {
        table_.reserve(init.size());
        for (const std::pair<K, V>& item : init) {
            insert(item.first, item.second);
        }
    }
    HashMap(const HashMap&) = default;
    HashMap(const HashMap& other, const A& allocator) : table_(other.table_, allocator) {}
    HashMap(HashMap&&) noexcept = default;
    HashMap& operator=(const HashMap&) = default;
    HashMap& operator=(HashMap&&) noexcept = default;

    // --- capacity --------------------------------------------------------------------------
    [[nodiscard]] usize size() const noexcept { return table_.size(); }
    [[nodiscard]] bool empty() const noexcept { return table_.size() == 0; }
    /// Number of slots (entries fit up to 3/4 of it before the table grows).
    [[nodiscard]] usize capacity() const noexcept { return table_.capacity(); }
    [[nodiscard]] const A& allocator() const noexcept { return table_.allocator(); }
    void reserve(usize count) { table_.reserve(count); }
    /// Destroys every entry; keeps the memory.
    void clear() noexcept { table_.clear(); }
    void swap(HashMap& other) noexcept { table_.swap(other.table_); }
    friend void swap(HashMap& a, HashMap& b) noexcept { a.swap(b); }

    // --- lookup ----------------------------------------------------------------------------
    /// Pointer to the value of `key`, or nullptr.
    [[nodiscard]] V* find(const K& key) { return valueAt(table_.find(key)); }
    [[nodiscard]] const V* find(const K& key) const { return valueAt(table_.find(key)); }
    template <typename Q>
        requires detail::HeterogeneousKey<Q, K, H, E>
    [[nodiscard]] V* find(const Q& key) {
        return valueAt(table_.find(key));
    }
    template <typename Q>
        requires detail::HeterogeneousKey<Q, K, H, E>
    [[nodiscard]] const V* find(const Q& key) const {
        return valueAt(table_.find(key));
    }

    [[nodiscard]] bool contains(const K& key) const { return table_.find(key) != kNpos; }
    template <typename Q>
        requires detail::HeterogeneousKey<Q, K, H, E>
    [[nodiscard]] bool contains(const Q& key) const {
        return table_.find(key) != kNpos;
    }

    /// Value of `key`; a missing key is a fatal error (CY_PANIC) in every build.
    [[nodiscard]] V& at(const K& key) { return *required(valueAt(table_.find(key))); }
    [[nodiscard]] const V& at(const K& key) const { return *required(valueAt(table_.find(key))); }
    template <typename Q>
        requires detail::HeterogeneousKey<Q, K, H, E>
    [[nodiscard]] V& at(const Q& key) {
        return *required(valueAt(table_.find(key)));
    }
    template <typename Q>
        requires detail::HeterogeneousKey<Q, K, H, E>
    [[nodiscard]] const V& at(const Q& key) const {
        return *required(valueAt(table_.find(key)));
    }

    /// Value of `key` if present, otherwise a copy of `fallback`.
    [[nodiscard]] V valueOr(const K& key, const V& fallback) const {
        const V* value = valueAt(table_.find(key));
        return value != nullptr ? *value : fallback;
    }
    template <typename Q>
        requires detail::HeterogeneousKey<Q, K, H, E>
    [[nodiscard]] V valueOr(const Q& key, const V& fallback) const {
        const V* value = valueAt(table_.find(key));
        return value != nullptr ? *value : fallback;
    }

    // --- insertion -------------------------------------------------------------------------
    /// Inserts V(args...) under `key` unless the key exists (the arguments are then untouched).
    template <typename... Args>
    InsertResult tryEmplace(const K& key, Args&&... args) {
        const auto position = table_.emplace(key, std::in_place, key, std::forward<Args>(args)...);
        return {table_.entry(position.index).value, position.inserted};
    }
    template <typename... Args>
    InsertResult tryEmplace(K&& key, Args&&... args) {
        const K& lookup = key; // hashed and compared before the key is moved into its slot
        const auto position = table_.emplace(lookup, std::in_place, std::move(key), std::forward<Args>(args)...);
        return {table_.entry(position.index).value, position.inserted};
    }

    /// Inserts unless the key exists (the existing value is kept).
    InsertResult insert(const K& key, const V& value) { return tryEmplace(key, value); }
    InsertResult insert(const K& key, V&& value) { return tryEmplace(key, std::move(value)); }
    InsertResult insert(K&& key, const V& value) { return tryEmplace(std::move(key), value); }
    InsertResult insert(K&& key, V&& value) { return tryEmplace(std::move(key), std::move(value)); }

    /// Inserts, or overwrites the existing value.
    template <typename U>
    InsertResult insertOrAssign(const K& key, U&& value) {
        const InsertResult result = tryEmplace(key, std::forward<U>(value));
        if (!result.inserted) {
            result.value = std::forward<U>(value);
        }
        return result;
    }
    template <typename U>
    InsertResult insertOrAssign(K&& key, U&& value) {
        const InsertResult result = tryEmplace(std::move(key), std::forward<U>(value));
        if (!result.inserted) {
            result.value = std::forward<U>(value);
        }
        return result;
    }

    /// Value of `key`, default-constructed first when the key is new.
    V& operator[](const K& key) { return tryEmplace(key).value; }
    V& operator[](K&& key) { return tryEmplace(std::move(key)).value; }

    // --- removal ---------------------------------------------------------------------------
    /// Removes `key`; false when it was absent.
    bool erase(const K& key) { return eraseIndex(table_.find(key)); }
    template <typename Q>
        requires detail::HeterogeneousKey<Q, K, H, E>
    bool erase(const Q& key) {
        return eraseIndex(table_.find(key));
    }

    /// Moves the value of `key` into `out` and removes the entry; false when the key was absent.
    bool take(const K& key, V& out) { return takeIndex(table_.find(key), out); }
    template <typename Q>
        requires detail::HeterogeneousKey<Q, K, H, E>
    bool take(const Q& key, V& out) {
        return takeIndex(table_.find(key), out);
    }

    /// Removes every entry for which pred(const K&, V&) is true; returns how many. The predicate
    /// may run more than once for an entry that stays: keep it free of side effects.
    template <typename Pred>
    usize eraseIf(Pred&& pred) {
        usize erased = 0;
        for (usize i = 0; i < table_.capacity();) {
            if (table_.occupied(i) && pred(std::as_const(table_.entry(i).key), table_.entry(i).value)) {
                table_.eraseAt(i); // may pull a later entry into slot i: examine it again
                ++erased;
            } else {
                ++i;
            }
        }
        return erased;
    }

    // --- iteration (unspecified order) -----------------------------------------------------
    [[nodiscard]] iterator begin() noexcept { return iterator(&table_, table_.nextOccupied(0)); }
    [[nodiscard]] iterator end() noexcept { return iterator(&table_, table_.capacity()); }
    [[nodiscard]] const_iterator begin() const noexcept { return const_iterator(&table_, table_.nextOccupied(0)); }
    [[nodiscard]] const_iterator end() const noexcept { return const_iterator(&table_, table_.capacity()); }
    [[nodiscard]] const_iterator cbegin() const noexcept { return begin(); }
    [[nodiscard]] const_iterator cend() const noexcept { return end(); }

    /// Same keys mapped to equal values (order-independent).
    friend bool operator==(const HashMap& a, const HashMap& b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (const auto entry : a) {
            const V* other = b.find(entry.key);
            if (other == nullptr || !(*other == entry.value)) {
                return false;
            }
        }
        return true;
    }

private:
    [[nodiscard]] V* valueAt(usize index) noexcept { return index == kNpos ? nullptr : &table_.entry(index).value; }
    [[nodiscard]] const V* valueAt(usize index) const noexcept {
        return index == kNpos ? nullptr : &table_.entry(index).value;
    }
    template <typename P>
    [[nodiscard]] static P* required(P* value) noexcept {
        if (CY_UNLIKELY(value == nullptr)) {
            detail::hashTableKeyNotFound();
        }
        return value;
    }
    bool eraseIndex(usize index) noexcept {
        if (index == kNpos) {
            return false;
        }
        table_.eraseAt(index);
        return true;
    }
    bool takeIndex(usize index, V& out) {
        if (index == kNpos) {
            return false;
        }
        out = std::move(table_.entry(index).value);
        table_.eraseAt(index);
        return true;
    }

    Table table_;
};

// ===================================================================================================
// HashSet<K>
// ===================================================================================================
template <typename K, typename H = Hasher, typename E = EqualTo, ContainerAllocator A = GlobalAllocator>
class HashSet {
    struct KeyOfSelf {
        [[nodiscard]] const K& operator()(const K& key) const noexcept { return key; }
    };
    using Table = detail::HashTable<K, KeyOfSelf, H, E, A>;

public:
    class const_iterator {
    public:
        using iterator_category = std::forward_iterator_tag;
        using iterator_concept = std::forward_iterator_tag;
        using value_type = K;
        using difference_type = isize;
        using reference = const K&;
        using pointer = const K*;

        const_iterator() noexcept = default;
        const_iterator(const Table* table, usize index) noexcept : table_(table), index_(index) {}

        [[nodiscard]] reference operator*() const noexcept { return table_->entry(index_); }
        [[nodiscard]] pointer operator->() const noexcept { return &table_->entry(index_); }
        const_iterator& operator++() noexcept {
            index_ = table_->nextOccupied(index_ + 1);
            return *this;
        }
        const_iterator operator++(int) noexcept {
            const_iterator copy = *this;
            ++*this;
            return copy;
        }
        friend bool operator==(const const_iterator& a, const const_iterator& b) noexcept {
            return a.index_ == b.index_;
        }

    private:
        const Table* table_ = nullptr;
        usize index_ = 0;
    };

    using key_type = K;
    using value_type = K;
    using allocator_type = A;
    using iterator = const_iterator;

    HashSet() noexcept = default;
    explicit HashSet(const A& allocator) noexcept : table_(allocator) {}
    explicit HashSet(usize reserveCount, const A& allocator = A()) : table_(allocator) { table_.reserve(reserveCount); }
    HashSet(std::initializer_list<K> init, const A& allocator = A()) : table_(allocator) {
        table_.reserve(init.size());
        for (const K& key : init) {
            insert(key);
        }
    }
    HashSet(const HashSet&) = default;
    HashSet(const HashSet& other, const A& allocator) : table_(other.table_, allocator) {}
    HashSet(HashSet&&) noexcept = default;
    HashSet& operator=(const HashSet&) = default;
    HashSet& operator=(HashSet&&) noexcept = default;

    [[nodiscard]] usize size() const noexcept { return table_.size(); }
    [[nodiscard]] bool empty() const noexcept { return table_.size() == 0; }
    [[nodiscard]] usize capacity() const noexcept { return table_.capacity(); }
    [[nodiscard]] const A& allocator() const noexcept { return table_.allocator(); }
    void reserve(usize count) { table_.reserve(count); }
    void clear() noexcept { table_.clear(); }
    void swap(HashSet& other) noexcept { table_.swap(other.table_); }
    friend void swap(HashSet& a, HashSet& b) noexcept { a.swap(b); }

    [[nodiscard]] bool contains(const K& key) const { return table_.find(key) != kNpos; }
    template <typename Q>
        requires detail::HeterogeneousKey<Q, K, H, E>
    [[nodiscard]] bool contains(const Q& key) const {
        return table_.find(key) != kNpos;
    }
    /// Pointer to the stored key equal to `key`, or nullptr.
    [[nodiscard]] const K* find(const K& key) const { return keyAt(table_.find(key)); }
    template <typename Q>
        requires detail::HeterogeneousKey<Q, K, H, E>
    [[nodiscard]] const K* find(const Q& key) const {
        return keyAt(table_.find(key));
    }

    /// true when the key was added, false when it was already present.
    bool insert(const K& key) { return table_.emplace(key, key).inserted; }
    bool insert(K&& key) {
        const K& lookup = key;
        return table_.emplace(lookup, std::move(key)).inserted;
    }

    bool erase(const K& key) { return eraseIndex(table_.find(key)); }
    template <typename Q>
        requires detail::HeterogeneousKey<Q, K, H, E>
    bool erase(const Q& key) {
        return eraseIndex(table_.find(key));
    }

    /// Removes every key for which pred(const K&) is true; returns how many. The predicate may
    /// run more than once for a key that stays: keep it free of side effects.
    template <typename Pred>
    usize eraseIf(Pred&& pred) {
        usize erased = 0;
        for (usize i = 0; i < table_.capacity();) {
            if (table_.occupied(i) && pred(std::as_const(table_.entry(i)))) {
                table_.eraseAt(i);
                ++erased;
            } else {
                ++i;
            }
        }
        return erased;
    }

    [[nodiscard]] const_iterator begin() const noexcept { return const_iterator(&table_, table_.nextOccupied(0)); }
    [[nodiscard]] const_iterator end() const noexcept { return const_iterator(&table_, table_.capacity()); }

    friend bool operator==(const HashSet& a, const HashSet& b) {
        if (a.size() != b.size()) {
            return false;
        }
        for (const K& key : a) {
            if (!b.contains(key)) {
                return false;
            }
        }
        return true;
    }

private:
    [[nodiscard]] const K* keyAt(usize index) const noexcept { return index == kNpos ? nullptr : &table_.entry(index); }
    bool eraseIndex(usize index) noexcept {
        if (index == kNpos) {
            return false;
        }
        table_.eraseAt(index);
        return true;
    }

    Table table_;
};

} // namespace cysokl
