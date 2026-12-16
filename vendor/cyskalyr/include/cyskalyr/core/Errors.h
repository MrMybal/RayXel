// CySkalyr - Errors.h
// Error codes of CySkalyr inside CySokl's Status / Result<T> model. The range 0x8100..0x81FF is
// reserved for CySkalyr (see CySokl's ConsumerHandoff.md).
//
// Hot-path functions never fail: their preconditions are checked by CY_ASSERT_MSG in debug builds.
// Only the "try" variants (tryInverse, tryNormalize...) report through these codes.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cyskalyr/core/Config.h"

#include "cysokl/types/Status.h"

namespace cyskalyr {

enum class MathError : u16 {
    SingularMatrix = 0x8100,  ///< The matrix has no inverse (determinant is zero or not finite).
    NonFiniteInput = 0x8101,  ///< An input holds NaN or infinity where a finite value is required.
    DegenerateInput = 0x8102, ///< Zero-length vector, zero-area triangle, empty range...
    NotNormalized = 0x8103,   ///< A unit vector / unit quaternion was required.
    OutOfDomain = 0x8104,     ///< An argument is outside the mathematical domain of the function.
};

inline constexpr u16 kMathErrorFirst = 0x8100;
inline constexpr u16 kMathErrorLast = 0x81FF;

[[nodiscard]] constexpr cysokl::ErrorCode toErrorCode(MathError error) noexcept {
    return static_cast<cysokl::ErrorCode>(static_cast<u16>(error));
}

/// True when `code` belongs to CySkalyr's range.
[[nodiscard]] constexpr bool isMathError(cysokl::ErrorCode code) noexcept {
    const auto value = static_cast<u16>(code);
    return value >= kMathErrorFirst && value <= kMathErrorLast;
}

/// `message` must be a string literal (Status never copies it).
[[nodiscard]] constexpr cysokl::Status makeStatus(MathError error, const char* message = nullptr) noexcept {
    return cysokl::Status(toErrorCode(error), message);
}

/// Stable lowercase name ("singular_matrix").
[[nodiscard]] constexpr const char* toString(MathError error) noexcept {
    switch (error) {
    case MathError::SingularMatrix: return "singular_matrix";
    case MathError::NonFiniteInput: return "non_finite_input";
    case MathError::DegenerateInput: return "degenerate_input";
    case MathError::NotNormalized: return "not_normalized";
    case MathError::OutOfDomain: return "out_of_domain";
    }
    return "unknown_math_error";
}

} // namespace cyskalyr
