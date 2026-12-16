// CySokl - Path.h
// Path: a file-system path held as UTF-8 text with '/' separators, on every platform.
//
//   Path saves = root / "Saved" / "Slot1.cysave";
//   saves.replaceExtension("bak");
//   if (saves.extension() == ".bak") { ... }
//
// - One spelling everywhere: '/' separates, the text is UTF-8. On Windows a '\' given at
//   construction becomes '/', and the conversion to the native wide form happens inside
//   FileSystem.h, never in user code.
// - Stored tidy: no trailing separator (except for a root), no doubled separators.
// - Purely lexical. A Path never touches the disk; FileSystem.h does.
// - Comparison is byte-wise, hence case-sensitive, on every platform: a path that differs only
//   by case is a different key even where the file system would open the same file.
// - Hashes like any string, so a HashMap<Path, V> accepts string_view lookups.
//
// Roots: "/" everywhere. On Windows also a drive ("C:/", or "C:" for a drive-relative path) and
// a network share ("//server/share/").
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/platform/Macros.h"
#include "cysokl/platform/Platform.h"
#include "cysokl/text/String.h"
#include "cysokl/types/Primitives.h"

#include <compare>
#include <string_view>

namespace cysokl {

class Path {
public:
    Path() noexcept = default;
    Path(std::string_view text) { assign(text); } // implicit: Path p = "Saved/Logs";
    Path(const char* text) { assign(text != nullptr ? std::string_view(text) : std::string_view()); }

    /// Replaces the path. The text is tidied: separators unified, doubled and trailing ones removed.
    CYSOKL_API void assign(std::string_view text);
    void clear() noexcept { text_.clear(); }

    // --- access ------------------------------------------------------------------------------
    [[nodiscard]] const String& string() const noexcept { return text_; }
    [[nodiscard]] std::string_view view() const noexcept { return text_.view(); }
    [[nodiscard]] const char* c_str() const noexcept { return text_.c_str(); }
    operator std::string_view() const noexcept { return text_.view(); } // implicit by design
    [[nodiscard]] bool empty() const noexcept { return text_.empty(); }

    // --- decomposition (views into this path) ------------------------------------------------
    /// The root: "/", "C:/", "C:", "//server/share/", or "" for a relative path.
    [[nodiscard]] CYSOKL_API std::string_view root() const noexcept;
    [[nodiscard]] bool isAbsolute() const noexcept;
    [[nodiscard]] bool isRelative() const noexcept { return !isAbsolute(); }

    /// The last component: "file.txt" in "a/b/file.txt". Empty for a root or an empty path.
    [[nodiscard]] CYSOKL_API std::string_view filename() const noexcept;
    /// The filename without its extension: "archive.tar" in "archive.tar.gz", ".profile" in ".profile".
    [[nodiscard]] CYSOKL_API std::string_view stem() const noexcept;
    /// The extension with its dot: ".gz" in "archive.tar.gz". Empty when there is none; a leading
    /// dot alone (".profile") is not an extension.
    [[nodiscard]] CYSOKL_API std::string_view extension() const noexcept;

    /// The path without its last component: "a/b" for "a/b/c", "/" for "/a", "" for "a".
    /// The parent of a root is that root.
    [[nodiscard]] CYSOKL_API Path parent() const;

    // --- composition -------------------------------------------------------------------------
    /// Appends a component or a relative path. An absolute `other` replaces this path.
    CYSOKL_API Path& operator/=(std::string_view other);
    [[nodiscard]] friend Path operator/(const Path& base, std::string_view other) {
        Path result(base);
        result /= other;
        return result;
    }

    /// Changes the extension of the filename. `extension` may come with or without its dot;
    /// empty removes it. No effect on a path without a filename.
    CYSOKL_API Path& replaceExtension(std::string_view extension);

    /// The same path with "." removed and ".." resolved where the text allows it. A ".." that
    /// would climb above the start of a relative path is kept; above a root it is dropped.
    [[nodiscard]] CYSOKL_API Path normalized() const;

    // --- comparison --------------------------------------------------------------------------
    friend bool operator==(const Path& a, const Path& b) noexcept { return a.view() == b.view(); }
    friend bool operator==(const Path& a, std::string_view b) noexcept { return a.view() == b; }
    friend bool operator==(const Path& a, const char* b) noexcept {
        return a.view() == (b != nullptr ? std::string_view(b) : std::string_view());
    }
    friend std::strong_ordering operator<=>(const Path& a, const Path& b) noexcept { return a.view() <=> b.view(); }

private:
    [[nodiscard]] usize rootLength() const noexcept;

    String text_;
};

inline bool Path::isAbsolute() const noexcept {
    const std::string_view r = root();
    // A drive alone ("C:") names a directory relative to that drive's current one; a network
    // share is a root with or without its closing separator.
    return !r.empty() && (r.back() == '/' || r.starts_with("//"));
}

} // namespace cysokl
