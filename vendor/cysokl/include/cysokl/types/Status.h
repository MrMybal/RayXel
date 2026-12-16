// CySokl - Status.h
// Explicit, exception-free error handling: ErrorCode, Status and Result<T>.
//
//   Result<Texture> load(Name path) {
//       CY_TRY(checkPath(path));                       // propagates a failed Status / Result
//       CY_TRY_ASSIGN(auto bytes, readFile(path));     // binds the value or propagates the error
//       if (bytes.empty()) return Status(ErrorCode::InvalidData, "empty texture file");
//       return Texture{...};
//   }
//
// Works with -fno-exceptions / _HAS_EXCEPTIONS=0. Accessing the value of a failed Result is a
// fatal error (CY_PANIC) in every build; operator* / operator-> only check in debug builds.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/diag/Assert.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace cysokl {

/// Generic error categories shared by every Cyngine module. Module-specific codes start at
/// ErrorCode::UserBase (e.g. static_cast<ErrorCode>(toUnderlying(ErrorCode::UserBase) + 12)).
enum class ErrorCode : u16 {
    Ok = 0,
    Unknown,
    InvalidArgument,
    OutOfRange,
    OutOfMemory,
    NotFound,
    AlreadyExists,
    NotSupported,
    NotImplemented,
    PermissionDenied,
    Timeout,
    WouldBlock,
    Cancelled,
    InvalidData,
    IoError,
    Overflow,
    InvalidState,
    VersionMismatch,
    Unavailable,
    Internal,
    UserBase = 0x8000,
};

/// Stable lowercase name ("not_found"); "user" for codes >= UserBase.
[[nodiscard]] CYSOKL_API const char* toString(ErrorCode code) noexcept;

/// Success or failure, with an optional message. The message must have static storage duration
/// (string literal): Status never allocates and is trivially copyable (16 bytes on 64-bit).
class [[nodiscard]] Status {
public:
    constexpr Status() noexcept = default;
    constexpr Status(ErrorCode code, const char* message = nullptr) noexcept : message_(message), code_(code) {}

    [[nodiscard]] static constexpr Status success() noexcept { return Status(); }

    [[nodiscard]] constexpr bool ok() const noexcept { return code_ == ErrorCode::Ok; }
    [[nodiscard]] constexpr bool failed() const noexcept { return code_ != ErrorCode::Ok; }
    [[nodiscard]] constexpr explicit operator bool() const noexcept { return ok(); }
    [[nodiscard]] constexpr ErrorCode code() const noexcept { return code_; }

    /// Never null: the message, or the code name when none was given.
    [[nodiscard]] const char* message() const noexcept { return message_ != nullptr ? message_ : toString(code_); }
    [[nodiscard]] constexpr bool hasMessage() const noexcept { return message_ != nullptr; }

    /// Explicitly discards the status (documents an intentionally ignored error).
    constexpr void ignore() const noexcept {}

    /// Statuses compare by code only (messages are informative).
    friend constexpr bool operator==(const Status& a, const Status& b) noexcept { return a.code_ == b.code_; }
    friend constexpr bool operator==(const Status& a, ErrorCode b) noexcept { return a.code_ == b; }

private:
    const char* message_ = nullptr;
    ErrorCode code_ = ErrorCode::Ok;
};

static_assert(std::is_trivially_copyable_v<Status>);

template <typename T>
class Result;

namespace detail {
template <typename T>
struct IsResult : std::false_type {};
template <typename T>
struct IsResult<Result<T>> : std::true_type {};

[[noreturn]] CY_COLD CYSOKL_API void resultAccessPanic(const Status& status) noexcept;

/// Extracts the Status of a Status or Result (used by CY_TRY).
constexpr const Status& toStatus(const Status& s) noexcept { return s; }
template <typename T>
constexpr Status toStatus(const Result<T>& r) noexcept {
    return r.status();
}
} // namespace detail

/// Either a value of type T or a failed Status. Never throws by itself.
template <typename T>
class [[nodiscard]] Result {
    static_assert(!std::is_reference_v<T>, "Result<T&> is not supported: use Result<T*> or std::reference_wrapper");
    static_assert(!std::is_same_v<std::remove_cv_t<T>, Status>, "Result<Status> is meaningless: use Status");
    static_assert(!std::is_array_v<T>, "Result<T[N]> is not supported: use std::array");

public:
    using ValueType = T;

    // --- construction from a value -----------------------------------------------------------
    Result(const T& value) noexcept(std::is_nothrow_copy_constructible_v<T>)
        requires std::is_copy_constructible_v<T>
    {
        std::construct_at(std::addressof(value_), value);
    }

    Result(T&& value) noexcept(std::is_nothrow_move_constructible_v<T>)
        requires std::is_move_constructible_v<T>
    {
        std::construct_at(std::addressof(value_), std::move(value));
    }

    /// Converting construction (Result<std::string> r = "text";).
    template <typename U>
        requires(!std::is_same_v<std::remove_cvref_t<U>, T> && !std::is_same_v<std::remove_cvref_t<U>, Status> &&
                 !std::is_same_v<std::remove_cvref_t<U>, ErrorCode> && !detail::IsResult<std::remove_cvref_t<U>>::value &&
                 !std::is_same_v<std::remove_cvref_t<U>, std::in_place_t> && std::is_constructible_v<T, U &&>)
    Result(U&& value) noexcept(std::is_nothrow_constructible_v<T, U&&>) {
        std::construct_at(std::addressof(value_), std::forward<U>(value));
    }

    template <typename... Args>
        requires std::is_constructible_v<T, Args&&...>
    explicit Result(std::in_place_t, Args&&... args) noexcept(std::is_nothrow_constructible_v<T, Args&&...>) {
        std::construct_at(std::addressof(value_), std::forward<Args>(args)...);
    }

    // --- construction from an error ----------------------------------------------------------
    /// An OK status carries no value: it is converted to ErrorCode::Internal (and asserts).
    Result(Status status) noexcept : status_(status) {
        CY_ASSERT_MSG(status.failed(), "Result<T> constructed from an OK Status without a value");
        if (status_.ok()) {
            status_ = Status(ErrorCode::Internal, "Result<T> constructed from an OK Status without a value");
        }
    }
    Result(ErrorCode code, const char* message = nullptr) noexcept : Result(Status(code, message)) {}

    // --- copy / move ---------------------------------------------------------------------------
    Result(const Result& other) noexcept(std::is_nothrow_copy_constructible_v<T>)
        requires std::is_copy_constructible_v<T>
        : status_(other.status_) {
        if (other.ok()) {
            std::construct_at(std::addressof(value_), other.value_);
        }
    }

    Result(Result&& other) noexcept(std::is_nothrow_move_constructible_v<T>)
        requires std::is_move_constructible_v<T>
        : status_(other.status_) {
        if (other.ok()) {
            std::construct_at(std::addressof(value_), std::move(other.value_));
        }
    }

    Result& operator=(const Result& other) noexcept(std::is_nothrow_copy_constructible_v<T> &&
                                                     std::is_nothrow_copy_assignable_v<T>)
        requires(std::is_copy_constructible_v<T> && std::is_copy_assignable_v<T>)
    {
        if (this != &other) {
            assignFrom(other);
        }
        return *this;
    }

    Result& operator=(Result&& other) noexcept(std::is_nothrow_move_constructible_v<T> &&
                                                std::is_nothrow_move_assignable_v<T>)
        requires(std::is_move_constructible_v<T> && std::is_move_assignable_v<T>)
    {
        if (this != &other) {
            assignFrom(std::move(other));
        }
        return *this;
    }

    ~Result() {
        if (status_.ok()) {
            std::destroy_at(std::addressof(value_));
        }
    }

    // --- observers -----------------------------------------------------------------------------
    [[nodiscard]] bool ok() const noexcept { return status_.ok(); }
    [[nodiscard]] bool failed() const noexcept { return status_.failed(); }
    [[nodiscard]] explicit operator bool() const noexcept { return ok(); }
    [[nodiscard]] Status status() const noexcept { return status_; }
    [[nodiscard]] ErrorCode code() const noexcept { return status_.code(); }

    /// Checked in every build: panics when the Result holds an error.
    [[nodiscard]] T& value() & noexcept {
        check();
        return value_;
    }
    [[nodiscard]] const T& value() const& noexcept {
        check();
        return value_;
    }
    /// Moves the value out (returned by value: no dangling reference to a temporary Result).
    [[nodiscard]] T value() && noexcept(std::is_nothrow_move_constructible_v<T>) {
        check();
        return std::move(value_);
    }

    /// Unchecked in release builds (CY_ASSERT in debug).
    [[nodiscard]] T& operator*() & noexcept {
        CY_ASSERT_MSG(ok(), "dereferencing a failed Result: %s", status_.message());
        return value_;
    }
    [[nodiscard]] const T& operator*() const& noexcept {
        CY_ASSERT_MSG(ok(), "dereferencing a failed Result: %s", status_.message());
        return value_;
    }
    [[nodiscard]] T* operator->() noexcept {
        CY_ASSERT_MSG(ok(), "dereferencing a failed Result: %s", status_.message());
        return std::addressof(value_);
    }
    [[nodiscard]] const T* operator->() const noexcept {
        CY_ASSERT_MSG(ok(), "dereferencing a failed Result: %s", status_.message());
        return std::addressof(value_);
    }

    template <typename U>
    [[nodiscard]] T valueOr(U&& fallback) const& {
        return ok() ? value_ : static_cast<T>(std::forward<U>(fallback));
    }
    template <typename U>
    [[nodiscard]] T valueOr(U&& fallback) && {
        return ok() ? std::move(value_) : static_cast<T>(std::forward<U>(fallback));
    }

    /// Explicitly discards the result.
    void ignore() const noexcept {}

private:
    void check() const noexcept {
        if (CY_UNLIKELY(!status_.ok())) {
            detail::resultAccessPanic(status_);
        }
    }

    template <typename R>
    void assignFrom(R&& other) {
        if (ok() && other.ok()) {
            value_ = std::forward<R>(other).value_;
        } else if (ok()) {
            std::destroy_at(std::addressof(value_));
            status_ = other.status_;
        } else if (other.ok()) {
            std::construct_at(std::addressof(value_), std::forward<R>(other).value_);
            status_ = Status();
        } else {
            status_ = other.status_;
        }
    }

    union {
        T value_;
    };
    Status status_;
};

/// Result<void>: a Status with the Result API, for generic code.
template <>
class [[nodiscard]] Result<void> {
public:
    using ValueType = void;
    Result() noexcept = default;
    Result(Status status) noexcept : status_(status) {}
    Result(ErrorCode code, const char* message = nullptr) noexcept : status_(code, message) {}

    [[nodiscard]] bool ok() const noexcept { return status_.ok(); }
    [[nodiscard]] bool failed() const noexcept { return status_.failed(); }
    [[nodiscard]] explicit operator bool() const noexcept { return ok(); }
    [[nodiscard]] Status status() const noexcept { return status_; }
    [[nodiscard]] ErrorCode code() const noexcept { return status_.code(); }
    void value() const noexcept {
        if (CY_UNLIKELY(!status_.ok())) {
            detail::resultAccessPanic(status_);
        }
    }
    void ignore() const noexcept {}

private:
    Status status_;
};

} // namespace cysokl

/// Evaluates `expr` (a Status or Result<U>); returns its Status from the enclosing function on
/// failure. The enclosing function must return Status or Result<V>.
#define CY_TRY(expr)                                                                               \
    do {                                                                                           \
        auto&& cyTryValue_ = (expr);                                                               \
        if (CY_UNLIKELY(!cyTryValue_.ok())) {                                                      \
            return ::cysokl::detail::toStatus(cyTryValue_);                                        \
        }                                                                                          \
    } while (false)

/// `CY_TRY_ASSIGN(auto x, makeX());` or `CY_TRY_ASSIGN(existing, makeX());`
/// Binds the value of a Result<U> or returns its Status from the enclosing function.
#define CY_TRY_ASSIGN(lhs, expr) CYSOKL_DETAIL_TRY_ASSIGN(CY_ANON_VAR(cyTryResult_), lhs, expr)
#define CYSOKL_DETAIL_TRY_ASSIGN(tmp, lhs, expr)                                                   \
    auto&& tmp = (expr);                                                                           \
    if (CY_UNLIKELY(!tmp.ok())) {                                                                  \
        return tmp.status();                                                                       \
    }                                                                                              \
    lhs = ::std::move(tmp).value()
