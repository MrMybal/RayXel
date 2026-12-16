// CySokl - Vector.h
// Heap-only dynamic array: SmallVector without inline storage (3 pointers + the allocator policy).
//
//   Vector<Vertex> vertices;                      // global hookable heap
//   Vector<DrawCall, AllocatorRef> calls(frame);  // any cysokl::Allocator (frame arena, pool...)
//
// Same API and guarantees as SmallVector (see SmallVector.h). Unlike std::vector, every allocation
// goes through cysokl::alignedAlloc or the chosen Allocator, never through operator new.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/containers/SmallVector.h"

namespace cysokl {

template <typename T, ContainerAllocator A = GlobalAllocator>
using Vector = SmallVector<T, 0, A>;

} // namespace cysokl
