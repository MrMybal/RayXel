// CySokl - Delegate.h
// Allocation-free callables.
//
//   FunctionRef<R(Args...)>               non-owning view of any callable (2 pointers). Ideal for
//                                         callback parameters: forEach(FunctionRef<void(int)> fn).
//                                         The referenced callable must outlive the FunctionRef.
//   SmallFunction<R(Args...), Bytes=32>   owning, move-only, type-erased callable stored INLINE.
//                                         Never allocates: a callable larger than `Bytes` is a
//                                         compile-time error (raise Bytes or capture less).
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/diag/Assert.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/types/Primitives.h"

#include <cstddef>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>

namespace cysokl {

template <typename Signature>
class FunctionRef;

template <typename R, typename... Args>
class FunctionRef<R(Args...)> {
    union Target {
        void* object;
        void (*function)();
    };
    using Thunk = R (*)(Target, Args...);

public:
    constexpr FunctionRef() noexcept = default;
    constexpr FunctionRef(std::nullptr_t) noexcept {}

    /// Free function / function pointer.
    template <typename F>
        requires(std::is_function_v<F> && std::is_invocable_r_v<R, F*, Args...>)
    FunctionRef(F* function) noexcept {
        if (function != nullptr) {
            target_.function = reinterpret_cast<void (*)()>(function);
            thunk_ = [](Target t, Args... args) -> R {
                auto* fn = reinterpret_cast<F*>(t.function);
                if constexpr (std::is_void_v<R>) {
                    fn(std::forward<Args>(args)...);
                } else {
                    return fn(std::forward<Args>(args)...);
                }
            };
        }
    }

    /// Any other callable object (lambda, functor), referenced - not copied.
    template <typename F>
        requires(!std::is_same_v<std::remove_cvref_t<F>, FunctionRef> && !std::is_function_v<std::remove_reference_t<F>> &&
                 !std::is_pointer_v<std::remove_cvref_t<F>> && std::is_invocable_r_v<R, F&, Args...>)
    FunctionRef(F&& callable) noexcept {
        target_.object = const_cast<void*>(static_cast<const void*>(std::addressof(callable)));
        thunk_ = [](Target t, Args... args) -> R {
            auto& fn = *static_cast<std::remove_reference_t<F>*>(t.object);
            if constexpr (std::is_void_v<R>) {
                fn(std::forward<Args>(args)...);
            } else {
                return fn(std::forward<Args>(args)...);
            }
        };
    }

    R operator()(Args... args) const {
        CY_ASSERT_MSG(thunk_ != nullptr, "calling an empty FunctionRef");
        return thunk_(target_, std::forward<Args>(args)...);
    }

    [[nodiscard]] constexpr explicit operator bool() const noexcept { return thunk_ != nullptr; }

private:
    Target target_{nullptr};
    Thunk thunk_ = nullptr;
};

template <typename Signature, usize InlineBytes = 32>
class SmallFunction;

template <typename R, typename... Args, usize InlineBytes>
class SmallFunction<R(Args...), InlineBytes> {
    static_assert(InlineBytes >= sizeof(void*), "SmallFunction needs room for at least a pointer");

    struct Ops {
        R (*invoke)(void* storage, Args... args);
        void (*relocate)(void* dst, void* src) noexcept; // move-construct into dst, destroy src
        void (*destroy)(void* storage) noexcept;
    };

    template <typename D>
    static R invokeImpl(void* storage, Args... args) {
        D& fn = *std::launder(static_cast<D*>(storage));
        if constexpr (std::is_void_v<R>) {
            fn(std::forward<Args>(args)...);
        } else {
            return fn(std::forward<Args>(args)...);
        }
    }
    template <typename D>
    static void relocateImpl(void* dst, void* src) noexcept {
        D* from = std::launder(static_cast<D*>(src));
        ::new (dst) D(std::move(*from));
        std::destroy_at(from);
    }
    template <typename D>
    static void destroyImpl(void* storage) noexcept {
        std::destroy_at(std::launder(static_cast<D*>(storage)));
    }
    /// One immutable ops table per callable type. A function-local static (rather than a member
    /// variable template) sidesteps MSVC's spurious C4268 on constexpr member variable templates.
    template <typename D>
    static const Ops* opsFor() noexcept {
        static constexpr Ops ops{&invokeImpl<D>, &relocateImpl<D>, &destroyImpl<D>};
        return &ops;
    }

public:
    static constexpr usize kInlineBytes = InlineBytes;

    SmallFunction() noexcept = default;
    SmallFunction(std::nullptr_t) noexcept {}

    template <typename F>
        requires(!std::is_same_v<std::remove_cvref_t<F>, SmallFunction> && !std::is_same_v<std::remove_cvref_t<F>, std::nullptr_t> &&
                 std::is_invocable_r_v<R, std::decay_t<F>&, Args...>)
    SmallFunction(F&& callable) noexcept(std::is_nothrow_constructible_v<std::decay_t<F>, F&&>) {
        using D = std::decay_t<F>;
        static_assert(sizeof(D) <= InlineBytes,
                      "callable too large for SmallFunction inline storage: increase InlineBytes or capture less");
        static_assert(alignof(D) <= alignof(std::max_align_t), "over-aligned callables are not supported");
        static_assert(std::is_nothrow_move_constructible_v<D>, "SmallFunction requires a nothrow-movable callable");
        if constexpr (std::is_pointer_v<D> || std::is_member_pointer_v<D>) {
            if (callable == nullptr) {
                return;
            }
        }
        ::new (static_cast<void*>(storage_)) D(std::forward<F>(callable));
        ops_ = opsFor<D>();
    }

    SmallFunction(SmallFunction&& other) noexcept { moveFrom(other); }

    SmallFunction& operator=(SmallFunction&& other) noexcept {
        if (this != &other) {
            reset();
            moveFrom(other);
        }
        return *this;
    }

    SmallFunction& operator=(std::nullptr_t) noexcept {
        reset();
        return *this;
    }

    SmallFunction(const SmallFunction&) = delete;
    SmallFunction& operator=(const SmallFunction&) = delete;

    ~SmallFunction() { reset(); }

    R operator()(Args... args) const {
        CY_ASSERT_MSG(ops_ != nullptr, "calling an empty SmallFunction");
        return ops_->invoke(const_cast<unsigned char*>(storage_), std::forward<Args>(args)...);
    }

    [[nodiscard]] explicit operator bool() const noexcept { return ops_ != nullptr; }

    void reset() noexcept {
        if (ops_ != nullptr) {
            ops_->destroy(storage_);
            ops_ = nullptr;
        }
    }

private:
    void moveFrom(SmallFunction& other) noexcept {
        if (other.ops_ != nullptr) {
            other.ops_->relocate(storage_, other.storage_);
            ops_ = other.ops_;
            other.ops_ = nullptr;
        }
    }

    alignas(std::max_align_t) unsigned char storage_[InlineBytes];
    const Ops* ops_ = nullptr;
};

} // namespace cysokl
