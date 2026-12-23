// CySokl - Path.cpp
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cysokl/io/Path.h"

#include "cysokl/containers/SmallVector.h"

namespace cysokl {

namespace {

[[nodiscard]] constexpr bool isSeparator(char c) noexcept {
#if CYSOKL_OS_WINDOWS
    return c == '/' || c == '\\';
#else
    return c == '/';
#endif
}

#if CYSOKL_OS_WINDOWS
[[nodiscard]] constexpr bool isDriveLetter(char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}
#endif

/// Length of the root at the start of a tidy path (separators already unified).
[[nodiscard]] usize rootLengthOf(std::string_view text) noexcept {
#if CYSOKL_OS_WINDOWS
    if (text.size() >= 2 && text[0] == '/' && text[1] == '/') {
        // "//server/share/": the share is part of the root.
        const usize server = text.find('/', 2);
        if (server == std::string_view::npos) {
            return text.size();
        }
        const usize share = text.find('/', server + 1);
        return share == std::string_view::npos ? text.size() : share + 1;
    }
    if (text.size() >= 2 && isDriveLetter(text[0]) && text[1] == ':') {
        return (text.size() >= 3 && text[2] == '/') ? 3 : 2;
    }
#endif
    return (!text.empty() && text[0] == '/') ? 1 : 0;
}

} // namespace

void Path::assign(std::string_view text) {
    String tidy;
    tidy.reserve(text.size());
    bool previousWasSeparator = false;
    for (usize i = 0; i < text.size(); ++i) {
        const char c = text[i];
        if (isSeparator(c)) {
#if CYSOKL_OS_WINDOWS
            // Two leading separators announce a network share: keep them both.
            const bool shareStart = i == 1 && previousWasSeparator;
#else
            const bool shareStart = false;
#endif
            if (!previousWasSeparator || shareStart) {
                tidy.append('/');
            }
            previousWasSeparator = true;
        } else {
            tidy.append(c);
            previousWasSeparator = false;
        }
    }
    // No trailing separator, unless it belongs to the root.
    const usize root = rootLengthOf(tidy.view());
    while (tidy.size() > root && tidy.back() == '/') {
        tidy.popBack();
    }
    text_ = std::move(tidy);
}

usize Path::rootLength() const noexcept { return rootLengthOf(text_.view()); }

std::string_view Path::root() const noexcept { return text_.view().substr(0, rootLength()); }

std::string_view Path::filename() const noexcept {
    const std::string_view text = text_.view();
    const usize root = rootLength();
    const usize slash = text.rfind('/');
    const usize start = (slash == std::string_view::npos || slash + 1 < root) ? root : slash + 1;
    return text.substr(start);
}

std::string_view Path::extension() const noexcept {
    const std::string_view name = filename();
    const usize dot = name.rfind('.');
    // No dot, a leading dot (".profile"), or the special names "." and "..": no extension.
    if (dot == std::string_view::npos || dot == 0 || name == "..") {
        return {};
    }
    return name.substr(dot);
}

std::string_view Path::stem() const noexcept {
    const std::string_view name = filename();
    return name.substr(0, name.size() - extension().size());
}

Path Path::parent() const {
    const std::string_view text = text_.view();
    const usize root = rootLength();
    const usize slash = text.rfind('/');
    Path result;
    if (slash == std::string_view::npos || slash < root) {
        // Nothing above the last component but the root (or nothing at all).
        result.text_.assign(text.substr(0, root));
    } else {
        result.text_.assign(text.substr(0, slash));
    }
    return result;
}

Path& Path::operator/=(std::string_view other) {
    const Path tail(other);
    if (tail.empty()) {
        return *this;
    }
    if (text_.empty() || tail.rootLength() != 0) {
        // An absolute path, or one that names its own drive, replaces what was there.
        *this = tail;
        return *this;
    }
    if (text_.back() != '/') {
#if CYSOKL_OS_WINDOWS
        // "C:" + "file" stays relative to the drive: "C:file", not "C:/file".
        if (!(text_.size() == 2 && rootLength() == 2)) {
            text_.append('/');
        }
#else
        text_.append('/');
#endif
    }
    text_.append(tail.view());
    return *this;
}

Path& Path::replaceExtension(std::string_view extension) {
    const std::string_view name = filename();
    if (name.empty() || name == "." || name == "..") {
        return *this;
    }
    // The view may point into this very path (its own extension() or stem()), which is cut before
    // the view is read. A copy of 15 bytes or less does not allocate.
    const String added(extension);
    text_.truncate(text_.size() - this->extension().size());
    if (!added.empty()) {
        if (added.front() != '.') {
            text_.append('.');
        }
        text_.append(added.view());
    }
    return *this;
}

Path Path::normalized() const {
    const std::string_view text = text_.view();
    const usize root = rootLength();
    const bool rooted = root != 0 && text[root - 1] == '/';

    SmallVector<std::string_view, 16> kept;
    usize position = root;
    while (position <= text.size()) {
        usize next = text.find('/', position);
        if (next == std::string_view::npos) {
            next = text.size();
        }
        const std::string_view part = text.substr(position, next - position);
        if (part == "..") {
            if (!kept.empty() && kept.back() != "..") {
                kept.pop_back();
            } else if (!rooted) {
                kept.push_back(part); // climbs above the start of a relative path: keep it
            }
        } else if (!part.empty() && part != ".") {
            kept.push_back(part);
        }
        position = next + 1;
    }

    Path result;
    result.text_.assign(text.substr(0, root));
    for (usize i = 0; i < kept.size(); ++i) {
        if (i != 0) {
            result.text_.append('/');
        }
        result.text_.append(kept[i]);
    }
    if (result.text_.empty() && !text.empty()) {
        result.text_.assign("."); // "a/.." is the current directory, not no path at all
    }
    return result;
}

} // namespace cysokl
