// CySokl - Name.cpp
// Global interned-string table.
//
// Structure
//   - id -> entry: two-level array of atomic pointers (4096 blocks x 4096 slots), lock-free reads.
//   - string -> id: 2 x 32 sharded open-addressing hash indexes (exact + ASCII-case-folded) with
//     atomic slots: lookups of existing names are lock-free (no atomic read-modify-write at all);
//     only the insertion of a NEW string takes its shard's mutex.
//   - entries live in append-only 64 KiB pages owned by the exact-index shards: never moved or
//     freed, so string_views handed out stay valid forever.
//
// Lock order: exact shard -> folded shard (never the reverse).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cysokl/hash/Name.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/diag/Trace.h"
#include "cysokl/hash/Hash.h"
#include "cysokl/memory/AlignedAlloc.h"
#include "cysokl/types/BitFlags.h"

#include <atomic>
#include <cstring>
#include <mutex>
#include <new>

namespace cysokl {
namespace {

constexpr u32 kBlockBits = 12;
constexpr u32 kBlockSize = 1u << kBlockBits;
constexpr u32 kMaxBlocks = 4096;
constexpr u32 kMaxIds = kBlockSize * kMaxBlocks; // 16,777,216 ids (id 0 = None)
constexpr u32 kShardBits = 5;
constexpr u32 kShardCount = 1u << kShardBits;
constexpr usize kPageSize = 64 * 1024;
constexpr usize kLargeEntry = kPageSize / 4;

struct EntryHeader {
    u32 length;
    u32 canonicalId;
    // followed by `length` chars + NUL
    [[nodiscard]] const char* text() const noexcept { return reinterpret_cast<const char*>(this + 1); }
    [[nodiscard]] char* text() noexcept { return reinterpret_cast<char*>(this + 1); }
};

using EntrySlot = std::atomic<const EntryHeader*>;

constexpr char foldAscii(char c) noexcept { return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c; }

bool equalsFolded(std::string_view a, const char* b, usize bLength) noexcept {
    if (a.size() != bLength) {
        return false;
    }
    for (usize i = 0; i < bLength; ++i) {
        if (foldAscii(a[i]) != foldAscii(b[i])) {
            return false;
        }
    }
    return true;
}

u64 hashExact(std::string_view text) noexcept { return xxh64(text.data(), text.size(), 0x4E616D65ull /* "Name" */); }

/// ASCII lower-casing of 8 bytes at once (SWAR): bytes 'A'..'Z' get bit 0x20, others unchanged.
constexpr u64 foldWord(u64 x) noexcept {
    constexpr u64 k01 = 0x0101010101010101ull;
    const u64 low7 = x & (0x7Full * k01);
    const u64 geA = low7 + (0x80ull - 'A') * k01;     // bit 7 set where byte >= 'A'
    const u64 gtZ = low7 + (0x80ull - 'Z' - 1) * k01; // bit 7 set where byte >  'Z'
    const u64 upper = geA & ~gtZ & ~x & (0x80ull * k01);
    return x | (upper >> 2); // 0x80 >> 2 == 0x20
}
// Bytes (little-endian) 'Z' 'A' ' ' '[' '@' 'a' 'z' 0x7F -> 'z' 'a' ' ' '[' '@' 'a' 'z' 0x7F
static_assert(foldWord(0x7F7A61405B20415Aull) == 0x7F7A61405B20617Aull);
// Non-ASCII bytes whose low 7 bits look like letters (0xC1, 0xDA) are left untouched.
static_assert(foldWord(0xC1DA000000000000ull) == 0xC1DA000000000000ull);

/// Hash of the ASCII-case-folded string (equal for strings that equalsFolded() considers equal).
u64 hashFolded(std::string_view text) noexcept {
    constexpr u64 kSeed = 0x666F6C64ull; // "fold"
    unsigned char buffer[256];
    const auto* src = reinterpret_cast<const unsigned char*>(text.data());
    usize remaining = text.size();
    const bool oneShot = remaining <= sizeof(buffer);
    Xxh64Stream stream(kSeed);
    while (true) {
        const usize n = remaining < sizeof(buffer) ? remaining : sizeof(buffer);
        usize i = 0;
        for (; i + 8 <= n; i += 8) {
            u64 word;
            std::memcpy(&word, src + i, 8);
            word = foldWord(word);
            std::memcpy(buffer + i, &word, 8);
        }
        for (; i < n; ++i) {
            buffer[i] = static_cast<unsigned char>(foldAscii(static_cast<char>(src[i])));
        }
        if (oneShot) {
            return xxh64(buffer, n, kSeed);
        }
        stream.update(buffer, n);
        src += n;
        remaining -= n;
        if (remaining == 0) {
            return stream.digest();
        }
    }
}

[[noreturn]] CY_COLD void outOfMemory() noexcept { CY_PANIC("cysokl::Name: out of memory"); }

// The table only grows and lives as long as the process: its blocks are taken with processAlloc(),
// so that a host that counts its memory does not take them for memory that failed to come back.
/// Append-only bump allocator for entries (accessed under the owning exact shard lock).
class EntryArena {
public:
    EntryHeader* allocate(usize length, std::atomic<usize>& reservedBytes) noexcept {
        const usize bytes = alignUp(sizeof(EntryHeader) + length + 1, alignof(EntryHeader));
        if (bytes >= kLargeEntry) {
            void* mem = processAlloc(bytes, alignof(EntryHeader));
            if (mem == nullptr) {
                outOfMemory();
            }
            reservedBytes.fetch_add(bytes, std::memory_order_relaxed);
            return static_cast<EntryHeader*>(mem);
        }
        if (page_ == nullptr || offset_ + bytes > kPageSize) {
            page_ = static_cast<unsigned char*>(processAlloc(kPageSize, 64));
            if (page_ == nullptr) {
                outOfMemory();
            }
            offset_ = 0;
            reservedBytes.fetch_add(kPageSize, std::memory_order_relaxed);
        }
        auto* entry = reinterpret_cast<EntryHeader*>(page_ + offset_);
        offset_ += bytes;
        return entry;
    }

private:
    unsigned char* page_ = nullptr;
    usize offset_ = 0;
};

/// Open-addressing (linear probing) map from a 32-bit hash tag to an id, readable WITHOUT any lock.
/// Each slot is a single atomic u64 = (tag << 32) | id (id 0 = empty), so readers always observe
/// consistent pairs. Writers are serialised by `mutex`. Growth publishes a new table; superseded
/// tables are retired but never freed (a lock-free reader may still be probing one), which costs
/// at most the size of the live table in total (geometric growth).
class IndexShard {
    struct Table {
        u32 mask;
        u32 reserved;
        Table* retired; ///< previous table, kept reachable (never freed)
        [[nodiscard]] std::atomic<u64>* slots() noexcept { return reinterpret_cast<std::atomic<u64>*>(this + 1); }
        [[nodiscard]] const std::atomic<u64>* slots() const noexcept {
            return reinterpret_cast<const std::atomic<u64>*>(this + 1);
        }
    };
    static_assert(sizeof(Table) % alignof(std::atomic<u64>) == 0);

public:
    /// Lock-free lookup; may run concurrently with insert().
    template <typename Match>
    [[nodiscard]] u32 find(u32 tag, const Match& match) const noexcept {
        const Table* t = table_.load(std::memory_order_acquire);
        if (t == nullptr) {
            return 0;
        }
        const std::atomic<u64>* slots = t->slots();
        for (u32 i = tag & t->mask;; i = (i + 1) & t->mask) {
            const u64 v = slots[i].load(std::memory_order_acquire);
            const auto id = static_cast<u32>(v);
            if (id == 0) {
                return 0;
            }
            if (static_cast<u32>(v >> 32) == tag && match(id)) {
                return id;
            }
        }
    }

    /// Caller holds `mutex`.
    void insert(u32 tag, u32 id, std::atomic<usize>& reservedBytes) noexcept {
        Table* t = table_.load(std::memory_order_relaxed);
        if (t == nullptr || (count_ + 1) * 4 > (t->mask + 1) * 3) {
            t = grow(t, reservedBytes);
        }
        std::atomic<u64>* slots = t->slots();
        for (u32 i = tag & t->mask;; i = (i + 1) & t->mask) {
            if (static_cast<u32>(slots[i].load(std::memory_order_relaxed)) == 0) {
                slots[i].store((static_cast<u64>(tag) << 32) | id, std::memory_order_release);
                ++count_;
                return;
            }
        }
    }

    std::mutex mutex; ///< serialises writers only

private:
    static Table* allocateTable(u32 capacity, std::atomic<usize>& reservedBytes) noexcept {
        const usize bytes = sizeof(Table) + sizeof(std::atomic<u64>) * capacity;
        void* mem = processAlloc(bytes, 64);
        if (mem == nullptr) {
            outOfMemory();
        }
        auto* t = ::new (mem) Table{capacity - 1, 0, nullptr};
        std::atomic<u64>* slots = t->slots();
        for (u32 i = 0; i < capacity; ++i) {
            ::new (static_cast<void*>(slots + i)) std::atomic<u64>(0);
        }
        reservedBytes.fetch_add(bytes, std::memory_order_relaxed);
        return t;
    }

    Table* grow(Table* old, std::atomic<usize>& reservedBytes) noexcept {
        const u32 capacity = old == nullptr ? 256u : (old->mask + 1) * 2;
        Table* fresh = allocateTable(capacity, reservedBytes);
        if (old != nullptr) {
            const std::atomic<u64>* from = old->slots();
            std::atomic<u64>* to = fresh->slots();
            for (u32 i = 0; i <= old->mask; ++i) {
                const u64 v = from[i].load(std::memory_order_relaxed);
                if (static_cast<u32>(v) == 0) {
                    continue;
                }
                u32 j = static_cast<u32>(v >> 32) & fresh->mask;
                while (static_cast<u32>(to[j].load(std::memory_order_relaxed)) != 0) {
                    j = (j + 1) & fresh->mask;
                }
                to[j].store(v, std::memory_order_relaxed);
            }
            fresh->retired = old;
        }
        table_.store(fresh, std::memory_order_release); // publishes the copied slots too
        return fresh;
    }

    std::atomic<Table*> table_{nullptr};
    u32 count_ = 0;
};

struct alignas(CY_CACHELINE_SIZE) ExactShard {
    IndexShard index;
    EntryArena arena;
};

struct alignas(CY_CACHELINE_SIZE) FoldedShard {
    IndexShard index;
};

class NameTable {
public:
    NameTable() noexcept {
        for (auto& block : blocks_) {
            block.store(nullptr, std::memory_order_relaxed);
        }
    }

    [[nodiscard]] const EntryHeader* entry(u32 id) const noexcept {
        const u32 block = id >> kBlockBits;
        if (block >= kMaxBlocks) {
            return nullptr;
        }
        const EntrySlot* slots = blocks_[block].load(std::memory_order_acquire);
        return slots != nullptr ? slots[id & (kBlockSize - 1)].load(std::memory_order_acquire) : nullptr;
    }

    /// Entry of an id obtained from an index (always published before being indexed).
    [[nodiscard]] const EntryHeader& publishedEntry(u32 id) const noexcept {
        const EntryHeader* e = entry(id);
        if (CY_UNLIKELY(e == nullptr)) {
            CY_PANIC("cysokl::Name: index references unpublished id %u", id);
        }
        return *e;
    }

    /// Lock-free.
    [[nodiscard]] u32 findExact(std::string_view text, u64 hash) const noexcept {
        return findExactIn(exact_[hash >> (64 - kShardBits)], text, hash);
    }

    /// Lock-free.
    [[nodiscard]] u32 findFolded(std::string_view text, u64 hash) const noexcept {
        return findFoldedIn(folded_[hash >> (64 - kShardBits)], text, hash);
    }

    u32 internExact(std::string_view text) {
        const u64 hash = hashExact(text);
        if (const u32 id = findExact(text, hash); id != 0) {
            return id;
        }
        CYSOKL_TRACE_SCOPE("CySokl/Name/Intern");
        ExactShard& shard = exact_[hash >> (64 - kShardBits)];
        std::unique_lock lock(shard.index.mutex);
        if (const u32 id = findExactIn(shard, text, hash); id != 0) {
            return id; // inserted by another thread meanwhile
        }
        if (text.size() > 0xFFFFFFFFull - 64) {
            CY_PANIC("cysokl::Name: string too long (%zu bytes)", text.size());
        }

        // 1. Build the entry (invisible to other threads until published).
        EntryHeader* e = shard.arena.allocate(text.size(), reservedBytes_);
        e->length = static_cast<u32>(text.size());
        std::memcpy(e->text(), text.data(), text.size());
        e->text()[text.size()] = '\0';
        const u32 id = nextId_.fetch_add(1, std::memory_order_relaxed);
        if (id >= kMaxIds) {
            CY_PANIC("cysokl::Name: table full (%u names)", kMaxIds - 1);
        }
        EntrySlot& slot = slotFor(id);

        // 2. Canonical (case-insensitive) id, then publication, under the folded shard lock so that
        //    anyone finding `id` through the folded index sees a published entry.
        const u64 foldedHash = hashFolded(text);
        FoldedShard& folded = folded_[foldedHash >> (64 - kShardBits)];
        {
            std::unique_lock foldedLock(folded.index.mutex);
            const u32 existing = findFoldedIn(folded, text, foldedHash);
            e->canonicalId = existing != 0 ? existing : id;
            slot.store(e, std::memory_order_release);
            if (existing == 0) {
                folded.index.insert(static_cast<u32>(foldedHash), id, reservedBytes_);
            }
        }

        // 3. Make it findable by exact spelling.
        shard.index.insert(static_cast<u32>(hash), id, reservedBytes_);
        stringBytes_.fetch_add(text.size(), std::memory_order_relaxed);
        return id;
    }

    u32 internFolded(std::string_view text) {
        const u64 foldedHash = hashFolded(text);
        if (const u32 id = findFolded(text, foldedHash); id != 0) {
            return id;
        }
        const u32 exactId = internExact(text);
        return publishedEntry(exactId).canonicalId;
    }

    [[nodiscard]] NameTableStats stats() const noexcept {
        NameTableStats s;
        const u32 next = nextId_.load(std::memory_order_relaxed);
        s.nameCount = next > 0 ? next - 1 : 0;
        s.stringBytes = stringBytes_.load(std::memory_order_relaxed);
        s.reservedBytes = reservedBytes_.load(std::memory_order_relaxed) + sizeof(NameTable);
        return s;
    }

private:
    u32 findExactIn(const ExactShard& shard, std::string_view text, u64 hash) const noexcept {
        return shard.index.find(static_cast<u32>(hash), [&](u32 id) {
            const EntryHeader& e = publishedEntry(id);
            return e.length == text.size() && std::memcmp(e.text(), text.data(), text.size()) == 0;
        });
    }

    u32 findFoldedIn(const FoldedShard& shard, std::string_view text, u64 hash) const noexcept {
        return shard.index.find(static_cast<u32>(hash), [&](u32 id) {
            const EntryHeader& e = publishedEntry(id);
            return equalsFolded(text, e.text(), e.length);
        });
    }

    EntrySlot& slotFor(u32 id) noexcept {
        std::atomic<EntrySlot*>& blockPtr = blocks_[id >> kBlockBits];
        EntrySlot* block = blockPtr.load(std::memory_order_acquire);
        if (block == nullptr) {
            void* mem = processAlloc(sizeof(EntrySlot) * kBlockSize, 64);
            if (mem == nullptr) {
                outOfMemory();
            }
            auto* fresh = static_cast<EntrySlot*>(mem);
            for (u32 i = 0; i < kBlockSize; ++i) {
                ::new (static_cast<void*>(fresh + i)) EntrySlot(nullptr);
            }
            EntrySlot* expected = nullptr;
            if (blockPtr.compare_exchange_strong(expected, fresh, std::memory_order_acq_rel, std::memory_order_acquire)) {
                block = fresh;
                reservedBytes_.fetch_add(sizeof(EntrySlot) * kBlockSize, std::memory_order_relaxed);
            } else {
                alignedFree(mem); // another shard created the block first
                block = expected;
            }
        }
        return block[id & (kBlockSize - 1)];
    }

    std::atomic<EntrySlot*> blocks_[kMaxBlocks];
    ExactShard exact_[kShardCount];
    FoldedShard folded_[kShardCount];
    std::atomic<u32> nextId_{1};
    std::atomic<usize> stringBytes_{0};
    std::atomic<usize> reservedBytes_{0};
};

/// Constructed on first use, intentionally never destroyed: Names stay valid during static
/// destruction of other translation units.
NameTable& table() noexcept {
    alignas(NameTable) static unsigned char storage[sizeof(NameTable)];
    static NameTable* instance = ::new (static_cast<void*>(storage)) NameTable();
    return *instance;
}

const EntryHeader* lookupEntry(u32 id) noexcept {
    if (id == 0) {
        return nullptr;
    }
    const EntryHeader* e = table().entry(id);
    CY_ASSERT_MSG(e != nullptr, "cysokl::Name: unknown id %u (Name::fromId misuse?)", id);
    return e;
}

} // namespace

Name::Name(std::string_view text, NameCase mode) {
    if (text.empty()) {
        return;
    }
    id_ = mode == NameCase::Sensitive ? table().internExact(text) : table().internFolded(text);
}

Name::Name(const char* text, NameCase mode) : Name(std::string_view(text != nullptr ? text : ""), mode) {}

Name Name::find(std::string_view text, NameCase mode) noexcept {
    if (text.empty()) {
        return Name();
    }
    NameTable& t = table();
    return Name::fromId(mode == NameCase::Sensitive ? t.findExact(text, hashExact(text))
                                                    : t.findFolded(text, hashFolded(text)));
}

std::string_view Name::view() const noexcept {
    const EntryHeader* e = lookupEntry(id_);
    return e != nullptr ? std::string_view(e->text(), e->length) : std::string_view();
}

const char* Name::c_str() const noexcept {
    const EntryHeader* e = lookupEntry(id_);
    return e != nullptr ? e->text() : "";
}

usize Name::size() const noexcept {
    const EntryHeader* e = lookupEntry(id_);
    return e != nullptr ? e->length : 0;
}

Name Name::canonical() const noexcept {
    const EntryHeader* e = lookupEntry(id_);
    return e != nullptr ? Name::fromId(e->canonicalId) : Name();
}

bool Name::equalsIgnoreCase(Name other) const noexcept {
    return id_ == other.id_ || canonical().id_ == other.canonical().id_;
}

int Name::compareLexical(Name a, Name b) noexcept {
    if (a.id_ == b.id_) {
        return 0;
    }
    const int c = a.view().compare(b.view());
    return c < 0 ? -1 : (c > 0 ? 1 : 0);
}

NameTableStats nameTableStats() noexcept { return table().stats(); }

} // namespace cysokl
