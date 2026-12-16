// CySokl - Allocator.cpp
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cysokl/memory/Allocator.h"

#include <new>

namespace cysokl {
namespace {

class GlobalHeapAllocator final : public Allocator {
public:
    void* allocate(usize size, usize alignment) noexcept override { return alignedAlloc(size, alignment); }
    void deallocate(void* ptr, usize /*size*/, usize /*alignment*/) noexcept override { alignedFree(ptr); }
    const char* name() const noexcept override { return "CySokl.Global"; }
};

} // namespace

Allocator& defaultAllocator() noexcept {
    // Built in static storage and never destroyed: containers freed during static destruction
    // (after a normal static object would be gone) still reach a live allocator.
    alignas(GlobalHeapAllocator) static unsigned char storage[sizeof(GlobalHeapAllocator)];
    static GlobalHeapAllocator* const instance = ::new (static_cast<void*>(storage)) GlobalHeapAllocator();
    return *instance;
}

} // namespace cysokl
