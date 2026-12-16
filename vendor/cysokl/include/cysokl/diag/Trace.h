// CySokl - Trace.h
// Optional CyInsightLib instrumentation. The application owns the session.
// All modules using instrumented templates must use the exported target's mode.
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

// Cyngine: the trace is on or off for the whole build. CyngineBuild defines CYINSIGHTLIB_ENABLED
// for every module, and this library follows it.
#ifndef CYSOKL_TRACE_ENABLED
#if defined(CYINSIGHTLIB_ENABLED)
#define CYSOKL_TRACE_ENABLED CYINSIGHTLIB_ENABLED
#else
#define CYSOKL_TRACE_ENABLED 0
#endif
#endif

#if CYSOKL_TRACE_ENABLED
#include <CyInsightLib/Macros.hpp>
#if !CYINSIGHTLIB_ENABLED
#error "CYSOKL_TRACE_ENABLED requires an enabled CyInsightLib runtime; link CySokl::CySokl in every consumer"
#endif
#define CYSOKL_TRACE_SCOPE(name) CYI_SCOPE(name)
#define CYSOKL_TRACE_LOG(level, category, message) CYI_LOG(level, category, message)
#define CYSOKL_TRACE_VALUE_DEFINE(id, name, unit, type) CYI_VALUE_DEFINE(id, name, unit, type)
#define CYSOKL_TRACE_VALUE_SET(id, value) CYI_VALUE_SET(id, value)
#else
// Arguments deliberately disappear, including references to SDK types or metric IDs.
#define CYSOKL_TRACE_SCOPE(...) ((void)0)
#define CYSOKL_TRACE_LOG(...) ((void)0)
#define CYSOKL_TRACE_VALUE_DEFINE(...) static_assert(true, "")
#define CYSOKL_TRACE_VALUE_SET(...) ((void)0)
#endif
