#pragma once

// Implementation-only: public headers and third-party sources are not instrumented.
// The CMake build always defines CYTEXYR_TRACE (0 or 1, from the CYTEXYR_TRACE option). A host
// that compiles these sources with its own build and says nothing follows CyInsightLib: the trace
// is then on or off for the whole build.
#ifndef CYTEXYR_TRACE
#if defined(CYINSIGHTLIB_ENABLED)
#define CYTEXYR_TRACE CYINSIGHTLIB_ENABLED
#else
#define CYTEXYR_TRACE 0
#endif
#endif

#if CYTEXYR_TRACE
#include <CyInsightLib/Macros.hpp>
#if !CYINSIGHTLIB_ENABLED
#error "CYTEXYR_TRACE requires an enabled CyInsightLib runtime"
#endif

#define CYTEXYR_TRACE_SCOPE(name) CYI_SCOPE(name)
#define CYTEXYR_TRACE_THREAD(name) CYI_THREAD_NAME(name)
#define CYTEXYR_TRACE_ADD(metric, value) CYI_COUNTER_ADD(::cytexyr::trace::metric, value)
#define CYTEXYR_TRACE_VALUE(metric, value) CYI_VALUE_SET(::cytexyr::trace::metric, value)
#define CYTEXYR_TRACE_ERROR(message) CYI_LOG(Error, "CyTexyr.Error", message)

namespace cytexyr::trace {
CYI_COUNTER_DEFINE(readBytes, "CyTexyr.IO.ReadBytes", "bytes");
CYI_COUNTER_DEFINE(writtenBytes, "CyTexyr.IO.WrittenBytes", "bytes");
CYI_COUNTER_DEFINE(tasks, "CyTexyr.Jobs.Tasks", "tasks");
CYI_COUNTER_DEFINE(mipRequests, "CyTexyr.Stream.MipRequests", "requests");
CYI_COUNTER_DEFINE(tileRequests, "CyTexyr.SVT.TileRequests", "requests");
CYI_VALUE_DEFINE(inputTexels, "CyTexyr.Cook.InputTexels", "texels", UInt64);
CYI_VALUE_DEFINE(outputBytes, "CyTexyr.Cook.OutputBytes", "bytes", UInt64);
CYI_VALUE_DEFINE(residentBytes, "CyTexyr.Stream.ResidentBytes", "bytes", UInt64);
} // namespace cytexyr::trace
#else
#define CYTEXYR_TRACE_SCOPE(...) ((void)0)
#define CYTEXYR_TRACE_THREAD(...) ((void)0)
#define CYTEXYR_TRACE_ADD(...) ((void)0)
#define CYTEXYR_TRACE_VALUE(...) ((void)0)
#define CYTEXYR_TRACE_ERROR(...) ((void)0)
#endif
