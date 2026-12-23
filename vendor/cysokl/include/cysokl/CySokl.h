// CySokl - CySokl.h
// Umbrella header: includes the whole public API. Prefer the granular headers in hot include paths.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Platform.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/platform/Endian.h"
#include "cysokl/platform/Cpu.h"

#include "cysokl/types/Primitives.h"
#include "cysokl/types/BitFlags.h"
#include "cysokl/types/Numeric.h"
#include "cysokl/types/Version.h"
#include "cysokl/types/Status.h"
#include "cysokl/types/Handle.h"
#include "cysokl/types/HandlePool.h"
#include "cysokl/types/Uuid.h"
#include "cysokl/types/Delegate.h"
#include "cysokl/types/TypeId.h"
#include "cysokl/types/Random.h"

#include "cysokl/hash/Hash.h"
#include "cysokl/hash/Hasher.h"
#include "cysokl/hash/Name.h"

#include "cysokl/text/Utf.h"
#include "cysokl/text/FixedString.h"
#include "cysokl/text/Parse.h"
#include "cysokl/text/String.h"

#include "cysokl/io/Path.h"
#include "cysokl/io/FileSystem.h"

#include "cysokl/containers/Span.h"
#include "cysokl/containers/SmallVector.h"
#include "cysokl/containers/Vector.h"
#include "cysokl/containers/FixedVector.h"
#include "cysokl/containers/RingBuffer.h"
#include "cysokl/containers/Bitset.h"
#include "cysokl/containers/HashMap.h"
#include "cysokl/containers/SlotMap.h"

#include "cysokl/memory/AlignedAlloc.h"
#include "cysokl/memory/Allocator.h"
#include "cysokl/memory/RefCounted.h"
#include "cysokl/memory/ScopeGuard.h"

#include "cysokl/thread/SpinLock.h"
#include "cysokl/thread/Mutex.h"
#include "cysokl/thread/Thread.h"
#include "cysokl/thread/AddressWait.h"

#include "cysokl/time/Clock.h"

#include "cysokl/diag/Assert.h"
#include "cysokl/diag/Trace.h"
