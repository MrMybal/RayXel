// CySkalyr - Version.cpp
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cyskalyr/core/Version.h"

#include "cyskalyr/core/Approx.h"

namespace cyskalyr {

cysokl::Version linkedVersion() noexcept {
    return kCySkalyrVersion;
}

const char* versionString() noexcept {
    return CYSKALYR_VERSION_STRING;
}

cysokl::Version builtAgainstCySoklVersion() noexcept {
    return cysokl::kCySoklVersion;
}

bool libraryFloatEnvironmentIsStrict() noexcept {
    return floatEnvironmentIsStrict();
}

} // namespace cyskalyr
