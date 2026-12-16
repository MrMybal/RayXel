// CySokl - Version.cpp
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cysokl/types/Version.h"

namespace cysokl {

Version linkedVersion() noexcept { return kCySoklVersion; }

const char* versionString() noexcept { return CYSOKL_VERSION_STRING; }

} // namespace cysokl
