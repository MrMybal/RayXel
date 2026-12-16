# Convenience wrapper around the NDK toolchain: Android arm64-v8a, API 28 by default.
#   cmake -S . -B build/android -G Ninja -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/android-arm64.cmake
# Requires ANDROID_NDK_HOME (or ANDROID_NDK_ROOT) to point at an installed NDK. Nothing is downloaded.
if(DEFINED ENV{ANDROID_NDK_HOME})
    set(_cyskalyr_ndk "$ENV{ANDROID_NDK_HOME}")
elseif(DEFINED ENV{ANDROID_NDK_ROOT})
    set(_cyskalyr_ndk "$ENV{ANDROID_NDK_ROOT}")
else()
    message(FATAL_ERROR "Set ANDROID_NDK_HOME or ANDROID_NDK_ROOT to an installed Android NDK")
endif()
if(NOT DEFINED ANDROID_ABI)
    set(ANDROID_ABI arm64-v8a)
endif()
if(NOT DEFINED ANDROID_PLATFORM)
    set(ANDROID_PLATFORM android-28)
endif()
include("${_cyskalyr_ndk}/build/cmake/android.toolchain.cmake")
