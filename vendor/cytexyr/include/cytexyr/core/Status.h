#pragma once

#include <cstdint>
#include <string>
#include <utility>

namespace cytexyr {

enum class StatusCode : std::uint32_t {
    ok = 0,
    invalidArgument,
    unsupported,
    ioError,
    corruptData,
    outOfRange,
    outOfMemory,
    notFound,
    internalError,
};

[[nodiscard]] const char* statusCodeName(StatusCode code) noexcept;

/// Lightweight error report. Functions never throw for data errors: they return a `Status`.
class Status {
public:
    Status() = default;
    Status(StatusCode code, std::string message) : m_code(code), m_message(std::move(message)) {}

    [[nodiscard]] static Status success() {
        return Status{};
    }

    [[nodiscard]] bool ok() const noexcept {
        return m_code == StatusCode::ok;
    }
    [[nodiscard]] explicit operator bool() const noexcept {
        return ok();
    }
    [[nodiscard]] StatusCode code() const noexcept {
        return m_code;
    }
    [[nodiscard]] const std::string& message() const noexcept {
        return m_message;
    }

private:
    StatusCode m_code = StatusCode::ok;
    std::string m_message;
};

} // namespace cytexyr

/// Propagates a non-ok `Status` to the caller.
#define CYTEXYR_RETURN_IF_ERROR(expr)                                                              \
    do {                                                                                           \
        ::cytexyr::Status cytexyrStatus_ = (expr);                                                 \
        if (!cytexyrStatus_.ok()) {                                                                \
            return cytexyrStatus_;                                                                 \
        }                                                                                          \
    } while (false)
