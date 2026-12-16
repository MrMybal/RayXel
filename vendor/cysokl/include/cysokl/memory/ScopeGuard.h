// CySokl - ScopeGuard.h
// Runs a callable when the scope exits (RAII cleanup without writing a class).
//
//   FILE* f = std::fopen(path, "rb");
//   CY_DEFER { std::fclose(f); };
//
//   auto guard = cysokl::makeScopeGuard([&] { rollback(); });
//   commit();
//   guard.dismiss();
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"

#include <type_traits>
#include <utility>

namespace cysokl {

template <typename F>
class [[nodiscard]] ScopeGuard {
public:
    static_assert(std::is_nothrow_invocable_v<F&> || std::is_invocable_v<F&>, "ScopeGuard needs a callable");

    explicit ScopeGuard(F&& fn) noexcept(std::is_nothrow_move_constructible_v<F>) : fn_(std::move(fn)) {}
    explicit ScopeGuard(const F& fn) noexcept(std::is_nothrow_copy_constructible_v<F>) : fn_(fn) {}

    ScopeGuard(ScopeGuard&& other) noexcept(std::is_nothrow_move_constructible_v<F>)
        : fn_(std::move(other.fn_)), active_(other.active_) {
        other.active_ = false;
    }

    ScopeGuard(const ScopeGuard&) = delete;
    ScopeGuard& operator=(const ScopeGuard&) = delete;
    ScopeGuard& operator=(ScopeGuard&&) = delete;

    ~ScopeGuard() noexcept {
        if (active_) {
            fn_();
        }
    }

    /// Cancels the pending call.
    void dismiss() noexcept { active_ = false; }
    [[nodiscard]] bool active() const noexcept { return active_; }

private:
    F fn_;
    bool active_ = true;
};

template <typename F>
[[nodiscard]] ScopeGuard<std::decay_t<F>> makeScopeGuard(F&& fn) {
    return ScopeGuard<std::decay_t<F>>(std::forward<F>(fn));
}

namespace detail {
struct DeferTag {};
template <typename F>
ScopeGuard<std::decay_t<F>> operator+(DeferTag, F&& fn) {
    return ScopeGuard<std::decay_t<F>>(std::forward<F>(fn));
}
} // namespace detail

} // namespace cysokl

/// CY_DEFER { statements; };  - executes the block when the enclosing scope exits (LIFO order).
#define CY_DEFER auto CY_ANON_VAR(cyDefer_) = ::cysokl::detail::DeferTag{} + [&]()
