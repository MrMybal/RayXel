// CySkalyr - optional instrumentation of compiled implementation boundaries.
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#if defined(CYSKALYR_TRACE_ENABLED) && CYSKALYR_TRACE_ENABLED
#include <CyInsightLib/Macros.hpp>
static_assert(CYINSIGHTLIB_ENABLED, "The shared CyInsightLib package must enable its instrumentation macros");
#define CYSKALYR_TRACE_SCOPE(name) CYI_SCOPE(name)
#define CYSKALYR_TRACE_VALUE_DEFINE(id, name, unit, type) CYI_VALUE_DEFINE(id, name, unit, type)
#define CYSKALYR_TRACE_VALUE_SET(id, value) CYI_VALUE_SET(id, value)
#else
// Disabled arguments disappear, including SDK names and any side effects.
#define CYSKALYR_TRACE_SCOPE(...) ((void)0)
#define CYSKALYR_TRACE_VALUE_DEFINE(...) static_assert(true, "")
#define CYSKALYR_TRACE_VALUE_SET(...) ((void)0)
#endif
