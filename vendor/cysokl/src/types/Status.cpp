// CySokl - Status.cpp
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cysokl/types/Status.h"

namespace cysokl {

const char* toString(ErrorCode code) noexcept {
    switch (code) {
    case ErrorCode::Ok: return "ok";
    case ErrorCode::Unknown: return "unknown";
    case ErrorCode::InvalidArgument: return "invalid_argument";
    case ErrorCode::OutOfRange: return "out_of_range";
    case ErrorCode::OutOfMemory: return "out_of_memory";
    case ErrorCode::NotFound: return "not_found";
    case ErrorCode::AlreadyExists: return "already_exists";
    case ErrorCode::NotSupported: return "not_supported";
    case ErrorCode::NotImplemented: return "not_implemented";
    case ErrorCode::PermissionDenied: return "permission_denied";
    case ErrorCode::Timeout: return "timeout";
    case ErrorCode::WouldBlock: return "would_block";
    case ErrorCode::Cancelled: return "cancelled";
    case ErrorCode::InvalidData: return "invalid_data";
    case ErrorCode::IoError: return "io_error";
    case ErrorCode::Overflow: return "overflow";
    case ErrorCode::InvalidState: return "invalid_state";
    case ErrorCode::VersionMismatch: return "version_mismatch";
    case ErrorCode::Unavailable: return "unavailable";
    case ErrorCode::Internal: return "internal";
    case ErrorCode::UserBase: break;
    }
    return static_cast<u16>(code) >= static_cast<u16>(ErrorCode::UserBase) ? "user" : "unknown";
}

namespace detail {

void resultAccessPanic(const Status& status) noexcept {
    ::cysokl::detail::panic(__FILE__, __LINE__, "cysokl::Result<T>::value()", "value() called on a failed Result (%s: %s)",
                            toString(status.code()), status.message());
}

} // namespace detail
} // namespace cysokl
