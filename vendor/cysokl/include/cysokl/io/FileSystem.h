// CySokl - FileSystem.h
// Files and directories, with Status / Result and no exception. Paths are cysokl::Path (UTF-8).
//
//   CY_TRY(fs::createDirectories(saves));
//   CY_TRY(fs::writeFileAtomic(saves / "slot1.cysave", bytes));   // never a half-written file
//
//   Vector<u8> content;
//   CY_TRY(fs::readFile(saves / "slot1.cysave", content));
//
//   fs::File log;
//   CY_TRY(log.open(saves / "session.log", fs::OpenMode::Write));
//   CY_TRY(log.writeAll(asBytes(line)));
//
// - Every function is synchronous and blocks the calling thread. Nothing here creates a thread.
// - Thread-safety: the free functions are safe from any thread. A File object belongs to one
//   thread at a time.
// - Errors carry a CySokl ErrorCode: NotFound, AlreadyExists, PermissionDenied, InvalidArgument,
//   OutOfRange, IoError for everything else the system reports.
// - Directory listings come sorted by name (byte order), so they are the same on every machine.
// - On Windows, remove(), removeAll() and rename() wait up to about 0.13 s when another process
//   (antivirus, indexer) briefly holds the file, instead of failing at once.
//
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#pragma once

#include "cysokl/containers/Span.h"
#include "cysokl/containers/Vector.h"
#include "cysokl/io/Path.h"
#include "cysokl/platform/Macros.h"
#include "cysokl/text/String.h"
#include "cysokl/types/Primitives.h"
#include "cysokl/types/Status.h"

namespace cysokl::fs {

enum class FileType : u8 {
    None,      ///< Nothing at that path.
    File,      ///< A regular file.
    Directory,
    Other,     ///< Something else: a device, a socket, a link that leads nowhere...
};

struct FileInfo {
    FileType type = FileType::None;
    u64 size = 0;           ///< Bytes, for a file.
    i64 modifiedTimeNs = 0; ///< Last write, in nanoseconds since 1970-01-01 UTC.
};

// --- queries ---------------------------------------------------------------------------------
/// What is at `path`. NotFound when there is nothing.
[[nodiscard]] CYSOKL_API Result<FileInfo> stat(const Path& path) noexcept;
[[nodiscard]] CYSOKL_API bool exists(const Path& path) noexcept;
[[nodiscard]] CYSOKL_API bool isFile(const Path& path) noexcept;
[[nodiscard]] CYSOKL_API bool isDirectory(const Path& path) noexcept;
/// True when both paths lead to the same file or directory, however they are spelled: case,
/// short names on Windows, links, "." and "..". False when either does not exist.
[[nodiscard]] CYSOKL_API bool sameFile(const Path& a, const Path& b) noexcept;

// --- directories -----------------------------------------------------------------------------
/// Creates the directory and every missing parent. Succeeds when it already exists.
[[nodiscard]] CYSOKL_API Status createDirectories(const Path& path) noexcept;

struct DirectoryEntry {
    String name;                    ///< The component alone, not the whole path.
    FileType type = FileType::None;
    u64 size = 0;                   ///< Bytes, for a file.
};

/// Fills `entries` with the content of a directory, sorted by name. "." and ".." are left out.
[[nodiscard]] CYSOKL_API Status listDirectory(const Path& path, Vector<DirectoryEntry>& entries) noexcept;

// --- removing, moving, copying ---------------------------------------------------------------
/// Removes a file or an empty directory, read-only or not. NotFound when there is nothing.
[[nodiscard]] CYSOKL_API Status remove(const Path& path) noexcept;
/// Removes a file, or a directory with everything below it. Succeeds when there is nothing.
[[nodiscard]] CYSOKL_API Status removeAll(const Path& path) noexcept;
/// Moves or renames. An existing file at `to` is replaced in one step when both are on the same
/// volume: a reader sees the old file or the new one, never a mix.
[[nodiscard]] CYSOKL_API Status rename(const Path& from, const Path& to) noexcept;
/// Copies a file with its permissions. AlreadyExists when `to` exists and `overwrite` is false. A
/// copy that fails halfway leaves no file at `to`.
[[nodiscard]] CYSOKL_API Status copyFile(const Path& from, const Path& to, bool overwrite = false) noexcept;

// --- whole files -----------------------------------------------------------------------------
/// Replaces the content of `bytes` with the content of the file.
[[nodiscard]] CYSOKL_API Status readFile(const Path& path, Vector<u8>& bytes) noexcept;
/// Replaces the content of `text` with the content of the file, taken as it is (no decoding).
[[nodiscard]] CYSOKL_API Status readTextFile(const Path& path, String& text) noexcept;
/// Creates or replaces the file. An interrupted write leaves a truncated file: use
/// writeFileAtomic() for anything that must survive a crash.
[[nodiscard]] CYSOKL_API Status writeFile(const Path& path, Span<const u8> bytes) noexcept;
/// Writes beside the destination, flushes to the disk, then renames over it: the file is either
/// the old one or the complete new one. Outside Windows it keeps the permissions of the old one.
[[nodiscard]] CYSOKL_API Status writeFileAtomic(const Path& path, Span<const u8> bytes) noexcept;

// --- well-known places -----------------------------------------------------------------------
/// The running executable. Empty when the system cannot tell.
[[nodiscard]] CYSOKL_API Path executablePath() noexcept;
[[nodiscard]] CYSOKL_API Path currentDirectory() noexcept;
/// A directory for temporary files, without a trailing separator.
[[nodiscard]] CYSOKL_API Path temporaryDirectory() noexcept;
/// `path` made absolute against the current directory, and normalized.
[[nodiscard]] CYSOKL_API Path absolute(const Path& path) noexcept;

// --- an open file ----------------------------------------------------------------------------
enum class OpenMode : u8 {
    Read,      ///< Existing file, reading. NotFound when absent.
    Write,     ///< Created or emptied, writing.
    Append,    ///< Created when absent; every write goes to the end.
    ReadWrite, ///< Existing file, reading and writing, content kept.
};

/// An open file. Closed by the destructor; call close() to learn whether closing failed.
class File {
public:
    File() noexcept = default;
    ~File() { static_cast<void>(close()); }
    File(File&& other) noexcept : native_(other.native_) { other.native_ = kClosed; }
    File& operator=(File&& other) noexcept {
        if (this != &other) {
            static_cast<void>(close());
            native_ = other.native_;
            other.native_ = kClosed;
        }
        return *this;
    }
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    /// Opens `path`. A file already open in this object is closed first.
    [[nodiscard]] CYSOKL_API Status open(const Path& path, OpenMode mode) noexcept;
    /// Closes the file. Safe on a closed object.
    CYSOKL_API Status close() noexcept;
    [[nodiscard]] bool isOpen() const noexcept { return native_ != kClosed; }

    /// Reads up to buffer.size() bytes and returns how many were read; 0 at the end of the file.
    [[nodiscard]] CYSOKL_API Result<usize> read(Span<u8> buffer) noexcept;
    /// Writes up to bytes.size() bytes and returns how many were written.
    [[nodiscard]] CYSOKL_API Result<usize> write(Span<const u8> bytes) noexcept;
    /// Fills the whole buffer. OutOfRange when the file ends first.
    [[nodiscard]] CYSOKL_API Status readExact(Span<u8> buffer) noexcept;
    /// Writes everything, in as many system calls as it takes.
    [[nodiscard]] CYSOKL_API Status writeAll(Span<const u8> bytes) noexcept;

    [[nodiscard]] CYSOKL_API Result<u64> size() noexcept;
    [[nodiscard]] CYSOKL_API Result<u64> position() noexcept;
    /// Moves to `offset` bytes from the start.
    [[nodiscard]] CYSOKL_API Status seek(u64 offset) noexcept;
    /// Asks the system to put what was written on the disk itself.
    [[nodiscard]] CYSOKL_API Status flush() noexcept;

private:
    static constexpr iptr kClosed = -1;
    iptr native_ = kClosed; ///< HANDLE on Windows, file descriptor elsewhere.
};

/// The bytes of a text, for writeFile() / File::writeAll().
[[nodiscard]] inline Span<const u8> asBytes(std::string_view text) noexcept {
    return Span<const u8>(reinterpret_cast<const u8*>(text.data()), text.size());
}

} // namespace cysokl::fs
