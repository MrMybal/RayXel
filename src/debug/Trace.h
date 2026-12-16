#pragma once

// Cyngine: the trace is on or off for the whole build. CyngineBuild defines CYINSIGHTLIB_ENABLED
// for every module, and this library follows it.
#ifndef RAYXEL_TRACE_ENABLED
#if defined(CYINSIGHTLIB_ENABLED)
#define RAYXEL_TRACE_ENABLED CYINSIGHTLIB_ENABLED
#else
#define RAYXEL_TRACE_ENABLED 0
#endif
#endif

#if RAYXEL_TRACE_ENABLED
#include <CyInsightLib/Macros.hpp>
#if !CYINSIGHTLIB_ENABLED
#error "RAYXEL_TRACE requires an enabled common CyInsightLib runtime"
#endif
#define RAYXEL_TRACE_SCOPE(name) CYI_SCOPE(name)
#define RAYXEL_TRACE_LOG(level, category, message) CYI_LOG(level, category, message)
#define RAYXEL_TRACE_VALUE_DEFINE(id, name, unit, type) CYI_VALUE_DEFINE(id, name, unit, type)
#define RAYXEL_TRACE_VALUE(id, value) CYI_VALUE_SET(id, value)
#else
#define RAYXEL_TRACE_SCOPE(...) ((void)0)
#define RAYXEL_TRACE_LOG(...) ((void)0)
#define RAYXEL_TRACE_VALUE_DEFINE(...) static_assert(true, "")
#define RAYXEL_TRACE_VALUE(...) ((void)0)
#endif
