// CySokl - FileSystem.cpp
// Copyright (c) 2026 MrMybal CyberAlien - MIT License
#include "cysokl/io/FileSystem.h"

#include "cysokl/containers/SmallVector.h"
#include "cysokl/platform/Platform.h"
#include "cysokl/text/Utf.h"

#include <algorithm>
#include <atomic>
#include <cwchar>

#if CYSOKL_OS_WINDOWS
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstdlib>
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#if CYSOKL_OS_APPLE
#include <mach-o/dyld.h>
#endif
#endif

namespace cysokl::fs {

namespace {

/// Largest single read or write handed to the system.
constexpr usize kMaxTransfer = usize(1) << 30;

#if CYSOKL_OS_WINDOWS

using NativePath = SmallVector<wchar_t, 300>;

[[nodiscard]] Status systemError(DWORD error, const char* what) noexcept {
    switch (error) {
        case ERROR_FILE_NOT_FOUND:
        case ERROR_PATH_NOT_FOUND:
        case ERROR_INVALID_DRIVE:
        case ERROR_BAD_NETPATH:
        case ERROR_BAD_NET_NAME:
            return Status(ErrorCode::NotFound, what);
        case ERROR_ACCESS_DENIED:
        case ERROR_SHARING_VIOLATION:
        case ERROR_LOCK_VIOLATION:
        case ERROR_WRITE_PROTECT:
            return Status(ErrorCode::PermissionDenied, what);
        case ERROR_FILE_EXISTS:
        case ERROR_ALREADY_EXISTS:
            return Status(ErrorCode::AlreadyExists, what);
        case ERROR_INVALID_NAME:
        case ERROR_BAD_PATHNAME:
        case ERROR_FILENAME_EXCED_RANGE:
        case ERROR_DIRECTORY:
            return Status(ErrorCode::InvalidArgument, what);
        case ERROR_NOT_ENOUGH_MEMORY:
        case ERROR_OUTOFMEMORY:
            return Status(ErrorCode::OutOfMemory, what);
        default:
            return Status(ErrorCode::IoError, what);
    }
}

/// The wide, backslash, NUL-terminated form the Windows API expects. Long absolute paths get the
/// "\\?\" prefix, which lifts the 260-character limit.
void toNative(const Path& path, NativePath& out) {
    Path normalized;
    std::string_view text = path.view();
    const wchar_t* prefix = L"";
    if (text.size() >= 240 && path.isAbsolute()) {
        normalized = path.normalized(); // the prefix switches off the system's own tidying
        text = normalized.view();
        if (text.starts_with("//")) {
            prefix = L"\\\\?\\UNC\\";
            text.remove_prefix(2);
        } else {
            prefix = L"\\\\?\\";
        }
    }
    const usize prefixLength = std::wcslen(prefix);
    const usize needed = utf8ToWide(text, nullptr, 0).required;
    out.resize(prefixLength + needed + 1);
    std::copy(prefix, prefix + prefixLength, out.data());
    wchar_t* body = out.data() + prefixLength;
    static_cast<void>(utf8ToWide(text, body, needed));
    for (usize i = 0; i < needed; ++i) {
        if (body[i] == L'/') {
            body[i] = L'\\';
        }
    }
    body[needed] = L'\0';
}

[[nodiscard]] String fromWide(std::wstring_view text) {
    String result;
    const usize needed = wideToUtf8(text, nullptr, 0).required;
    result.resize(needed);
    static_cast<void>(wideToUtf8(text, result.data(), needed));
    return result;
}

[[nodiscard]] HANDLE handleOf(iptr native) noexcept { return reinterpret_cast<HANDLE>(native); }

/// Other processes (antivirus, search indexer) open a file for an instant right after it is written
/// or renamed. Removing or renaming it during that instant fails although nothing is wrong, so
/// these operations are tried again for a bounded time: 1 + 2 + ... + 64 ms, about 0.13 s at most.
constexpr u32 kTransientRetries = 7;

[[nodiscard]] bool isTransient(DWORD error) noexcept {
    return error == ERROR_SHARING_VIOLATION || error == ERROR_LOCK_VIOLATION || error == ERROR_ACCESS_DENIED;
}

/// Waits before attempt number ttempt + 1. False when the attempts are used up.
[[nodiscard]] bool waitBeforeRetry(u32 attempt) noexcept {
    if (attempt >= kTransientRetries) {
        return false;
    }
    ::Sleep(1u << attempt);
    return true;
}

#ifndef FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE
#define FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE 0x00000010 // Windows 10 1809 and later
#endif

/// Removes a file or an empty directory marked read-only, which DeleteFile and RemoveDirectory
/// refuse. The mark is ignored rather than cleared: it belongs to the file, so clearing it would
/// also change the other names (hard links) of a file that stays. Returns the system's error.
[[nodiscard]] DWORD removeReadOnly(const NativePath& native, DWORD attributes) noexcept {
    // The link itself, not what it leads to; backup semantics open a directory too.
    const HANDLE handle = ::CreateFileW(native.data(), DELETE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                        nullptr, OPEN_EXISTING,
                                        FILE_FLAG_OPEN_REPARSE_POINT | FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        return ::GetLastError();
    }
    FILE_DISPOSITION_INFO_EX disposition{};
    disposition.Flags = FILE_DISPOSITION_FLAG_DELETE | FILE_DISPOSITION_FLAG_POSIX_SEMANTICS |
                        FILE_DISPOSITION_FLAG_IGNORE_READONLY_ATTRIBUTE;
    DWORD error = ERROR_SUCCESS;
    if (::SetFileInformationByHandle(handle, FileDispositionInfoEx, &disposition, sizeof(disposition)) == 0) {
        error = ::GetLastError();
    }
    ::CloseHandle(handle);
    if (error != ERROR_INVALID_PARAMETER && error != ERROR_NOT_SUPPORTED && error != ERROR_INVALID_FUNCTION) {
        return error;
    }

    // An older Windows, or a file system without that request (FAT, some network shares): the mark
    // has to be cleared, for every name of the file, and is put back when the removal fails.
    const DWORD writable = attributes & ~static_cast<DWORD>(FILE_ATTRIBUTE_READONLY);
    if (::SetFileAttributesW(native.data(), writable != 0 ? writable : FILE_ATTRIBUTE_NORMAL) == 0) {
        return ::GetLastError();
    }
    const bool directory = (attributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
    if ((directory ? ::RemoveDirectoryW(native.data()) : ::DeleteFileW(native.data())) != 0) {
        return ERROR_SUCCESS;
    }
    error = ::GetLastError();
    ::SetFileAttributesW(native.data(), attributes);
    return error;
}

[[nodiscard]] i64 unixNanoseconds(FILETIME time) noexcept {
    // FILETIME counts 100 ns steps from 1601-01-01; 1970-01-01 is 116444736000000000 steps later.
    const u64 ticks = (static_cast<u64>(time.dwHighDateTime) << 32) | time.dwLowDateTime;
    return (static_cast<i64>(ticks) - 116444736000000000LL) * 100;
}

[[nodiscard]] FileType typeOf(DWORD attributes) noexcept {
    if ((attributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
        return FileType::Directory;
    }
    return (attributes & FILE_ATTRIBUTE_DEVICE) != 0 ? FileType::Other : FileType::File;
}

/// A directory that is really one, not a link or a junction to one: safe to empty.
[[nodiscard]] bool isOwnDirectory(const Path& path) noexcept {
    NativePath native;
    toNative(path, native);
    const DWORD attributes = ::GetFileAttributesW(native.data());
    return attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_DIRECTORY) != 0 &&
           (attributes & FILE_ATTRIBUTE_REPARSE_POINT) == 0;
}

[[nodiscard]] Status createOneDirectory(const Path& path) noexcept {
    NativePath native;
    toNative(path, native);
    if (::CreateDirectoryW(native.data(), nullptr) != 0) {
        return Status::success();
    }
    const DWORD error = ::GetLastError();
    if (error == ERROR_ALREADY_EXISTS && isDirectory(path)) {
        return Status::success();
    }
    return systemError(error, "cannot create the directory");
}

[[nodiscard]] u64 currentProcessId() noexcept { return ::GetCurrentProcessId(); }

#else // POSIX

[[nodiscard]] Status systemError(int error, const char* what) noexcept {
    switch (error) {
        case ENOENT:
        case ENOTDIR:
            return Status(ErrorCode::NotFound, what);
        case EACCES:
        case EPERM:
        case EROFS:
            return Status(ErrorCode::PermissionDenied, what);
        case EEXIST:
        case ENOTEMPTY:
            return Status(ErrorCode::AlreadyExists, what);
        case EINVAL:
        case ENAMETOOLONG:
        case EISDIR:
            return Status(ErrorCode::InvalidArgument, what);
        case ENOMEM:
            return Status(ErrorCode::OutOfMemory, what);
        default:
            return Status(ErrorCode::IoError, what);
    }
}

[[nodiscard]] int descriptorOf(iptr native) noexcept { return static_cast<int>(native); }

/// open(), not interrupted by a signal. `permissions` are those of a file it creates.
[[nodiscard]] int openDescriptor(const Path& path, int flags, mode_t permissions) noexcept {
    int descriptor = -1;
    do {
        descriptor = ::open(path.c_str(), flags | O_CLOEXEC, permissions);
    } while (descriptor < 0 && errno == EINTR);
    return descriptor;
}

[[nodiscard]] bool sameIdentity(const struct stat& a, const struct stat& b) noexcept {
    return a.st_dev == b.st_dev && a.st_ino == b.st_ino;
}

[[nodiscard]] Status copyContent(int source, int target) noexcept {
    u8 buffer[64 * 1024];
    for (;;) {
        const ssize_t count = ::read(source, buffer, sizeof(buffer));
        if (count == 0) {
            return Status::success();
        }
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            return systemError(errno, "cannot read the file");
        }
        for (ssize_t done = 0; done < count;) {
            const ssize_t written = ::write(target, buffer + done, static_cast<usize>(count - done));
            if (written < 0 && errno != EINTR) {
                return systemError(errno, "cannot write the file");
            }
            done += written > 0 ? written : 0;
        }
    }
}

[[nodiscard]] FileType typeOf(mode_t mode) noexcept {
    if (S_ISREG(mode)) {
        return FileType::File;
    }
    return S_ISDIR(mode) ? FileType::Directory : FileType::Other;
}

[[nodiscard]] i64 unixNanoseconds(const struct stat& info) noexcept {
#if CYSOKL_OS_APPLE
    return static_cast<i64>(info.st_mtimespec.tv_sec) * 1000000000LL + info.st_mtimespec.tv_nsec;
#else
    return static_cast<i64>(info.st_mtim.tv_sec) * 1000000000LL + info.st_mtim.tv_nsec;
#endif
}

/// A directory that is really one, not a link to one: safe to empty.
[[nodiscard]] bool isOwnDirectory(const Path& path) noexcept {
    struct stat info {};
    return ::lstat(path.c_str(), &info) == 0 && S_ISDIR(info.st_mode);
}

[[nodiscard]] Status createOneDirectory(const Path& path) noexcept {
    if (::mkdir(path.c_str(), 0755) == 0) {
        return Status::success();
    }
    const int error = errno;
    if (error == EEXIST && isDirectory(path)) {
        return Status::success();
    }
    return systemError(error, "cannot create the directory");
}

[[nodiscard]] u64 currentProcessId() noexcept { return static_cast<u64>(::getpid()); }

#endif

std::atomic<u32> gTemporaryCounter{0};

} // namespace

// ---------------------------------------------------------------------------------------------
// Queries
// ---------------------------------------------------------------------------------------------
Result<FileInfo> stat(const Path& path) noexcept {
    if (path.empty()) {
        return Status(ErrorCode::InvalidArgument, "empty path");
    }
    FileInfo result;
#if CYSOKL_OS_WINDOWS
    NativePath native;
    toNative(path, native);
    WIN32_FILE_ATTRIBUTE_DATA data{};
    if (::GetFileAttributesExW(native.data(), GetFileExInfoStandard, &data) == 0) {
        return systemError(::GetLastError(), "cannot read the file information");
    }
    result.type = typeOf(data.dwFileAttributes);
    result.size = (static_cast<u64>(data.nFileSizeHigh) << 32) | data.nFileSizeLow;
    result.modifiedTimeNs = unixNanoseconds(data.ftLastWriteTime);
#else
    struct stat info {};
    if (::stat(path.c_str(), &info) != 0) {
        return systemError(errno, "cannot read the file information");
    }
    result.type = typeOf(info.st_mode);
    result.size = static_cast<u64>(info.st_size);
    result.modifiedTimeNs = unixNanoseconds(info);
#endif
    if (result.type != FileType::File) {
        result.size = 0;
    }
    return result;
}

bool exists(const Path& path) noexcept { return stat(path).ok(); }

bool isFile(const Path& path) noexcept {
    const Result<FileInfo> info = stat(path);
    return info.ok() && info.value().type == FileType::File;
}

bool isDirectory(const Path& path) noexcept {
    const Result<FileInfo> info = stat(path);
    return info.ok() && info.value().type == FileType::Directory;
}

namespace {

/// What identifies a file on its system: the volume and the file's number on it.
struct FileIdentity {
    u64 volume = 0;
    u64 index = 0;
};

bool identify(const Path& path, FileIdentity& identity) noexcept {
    if (path.empty()) {
        return false;
    }
#if CYSOKL_OS_WINDOWS
    NativePath native;
    toNative(path, native);
    // FILE_FLAG_BACKUP_SEMANTICS opens a directory too; no access is asked for, only the handle.
    const HANDLE handle = ::CreateFileW(native.data(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                                        nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        return false;
    }
    BY_HANDLE_FILE_INFORMATION information{};
    const bool known = ::GetFileInformationByHandle(handle, &information) != 0;
    ::CloseHandle(handle);
    if (!known) {
        return false;
    }
    identity.volume = information.dwVolumeSerialNumber;
    identity.index = (static_cast<u64>(information.nFileIndexHigh) << 32) | information.nFileIndexLow;
#else
    struct stat info {};
    if (::stat(path.c_str(), &info) != 0) {
        return false;
    }
    identity.volume = static_cast<u64>(info.st_dev);
    identity.index = static_cast<u64>(info.st_ino);
#endif
    return true;
}

} // namespace

bool sameFile(const Path& a, const Path& b) noexcept {
    FileIdentity x;
    FileIdentity y;
    return identify(a, x) && identify(b, y) && x.volume == y.volume && x.index == y.index;
}

// ---------------------------------------------------------------------------------------------
// Directories
// ---------------------------------------------------------------------------------------------
Status createDirectories(const Path& path) noexcept {
    if (path.empty()) {
        return Status(ErrorCode::InvalidArgument, "empty path");
    }
    if (isDirectory(path)) {
        return Status::success();
    }
    const Path parent = path.parent();
    if (!parent.empty() && !(parent == path) && !isDirectory(parent)) {
        CY_TRY(createDirectories(parent));
    }
    return createOneDirectory(path);
}

Status listDirectory(const Path& path, Vector<DirectoryEntry>& entries) noexcept {
    entries.clear();
    if (!isDirectory(path)) {
        return exists(path) ? Status(ErrorCode::InvalidArgument, "not a directory")
                            : Status(ErrorCode::NotFound, "no such directory");
    }
#if CYSOKL_OS_WINDOWS
    NativePath pattern;
    toNative(path / "*", pattern);
    WIN32_FIND_DATAW data{};
    const HANDLE search = ::FindFirstFileW(pattern.data(), &data);
    if (search == INVALID_HANDLE_VALUE) {
        const DWORD error = ::GetLastError();
        // An empty root directory has no "." entry: that is an empty listing, not an error.
        return error == ERROR_FILE_NOT_FOUND ? Status::success() : systemError(error, "cannot list the directory");
    }
    do {
        const std::wstring_view name(data.cFileName);
        if (name == L"." || name == L"..") {
            continue;
        }
        DirectoryEntry entry;
        entry.name = fromWide(name);
        entry.type = typeOf(data.dwFileAttributes);
        entry.size = entry.type == FileType::File
                         ? (static_cast<u64>(data.nFileSizeHigh) << 32) | data.nFileSizeLow
                         : 0;
        entries.push_back(std::move(entry));
    } while (::FindNextFileW(search, &data) != 0);
    const DWORD last = ::GetLastError();
    ::FindClose(search);
    if (last != ERROR_NO_MORE_FILES) {
        return systemError(last, "cannot list the directory");
    }
#else
    DIR* directory = ::opendir(path.c_str());
    if (directory == nullptr) {
        return systemError(errno, "cannot list the directory");
    }
    for (;;) {
        errno = 0;
        const dirent* item = ::readdir(directory);
        if (item == nullptr) {
            break;
        }
        const std::string_view name(item->d_name);
        if (name == "." || name == "..") {
            continue;
        }
        DirectoryEntry entry;
        entry.name = name;
        const Result<FileInfo> info = stat(path / name);
        entry.type = info.ok() ? info.value().type : FileType::Other;
        entry.size = info.ok() ? info.value().size : 0;
        entries.push_back(std::move(entry));
    }
    const int last = errno;
    ::closedir(directory);
    if (last != 0) {
        return systemError(last, "cannot list the directory");
    }
#endif
    std::sort(entries.begin(), entries.end(),
              [](const DirectoryEntry& a, const DirectoryEntry& b) { return a.name.view() < b.name.view(); });
    return Status::success();
}

// ---------------------------------------------------------------------------------------------
// Removing, moving, copying
// ---------------------------------------------------------------------------------------------
namespace {

/// remove(), told whether the directory was just emptied by removeAll().
[[nodiscard]] Status removeOne(const Path& path, [[maybe_unused]] bool afterEmptying) noexcept {
    if (path.empty()) {
        return Status(ErrorCode::InvalidArgument, "empty path");
    }
#if CYSOKL_OS_WINDOWS
    NativePath native;
    toNative(path, native);
    const DWORD attributes = ::GetFileAttributesW(native.data());
    if (attributes == INVALID_FILE_ATTRIBUTES) {
        return systemError(::GetLastError(), "nothing to remove");
    }
    const bool directory = (attributes & FILE_ATTRIBUTE_DIRECTORY) != 0;
    const bool readOnly = (attributes & FILE_ATTRIBUTE_READONLY) != 0;
    for (u32 attempt = 0;; ++attempt) {
        DWORD error = ERROR_SUCCESS;
        if (readOnly) {
            error = removeReadOnly(native, attributes);
        } else if ((directory ? ::RemoveDirectoryW(native.data()) : ::DeleteFileW(native.data())) == 0) {
            error = ::GetLastError();
        }
        if (error == ERROR_SUCCESS) {
            break;
        }
        // A file deleted while someone still holds it disappears only when they let go: its
        // directory looks non-empty until then. Worth waiting for only after emptying it.
        const bool pendingChildren = afterEmptying && error == ERROR_DIR_NOT_EMPTY;
        if ((isTransient(error) || pendingChildren) && waitBeforeRetry(attempt)) {
            continue;
        }
        return error == ERROR_DIR_NOT_EMPTY ? Status(ErrorCode::AlreadyExists, "the directory is not empty")
                                            : systemError(error, "cannot remove");
    }
#else
    struct stat info {};
    if (::lstat(path.c_str(), &info) != 0) {
        return systemError(errno, "nothing to remove");
    }
    const int removed = S_ISDIR(info.st_mode) ? ::rmdir(path.c_str()) : ::unlink(path.c_str());
    if (removed != 0) {
        const int error = errno;
        return error == ENOTEMPTY || error == EEXIST ? Status(ErrorCode::AlreadyExists, "the directory is not empty")
                                                     : systemError(error, "cannot remove");
    }
#endif
    return Status::success();
}

} // namespace

Status remove(const Path& path) noexcept { return removeOne(path, false); }

Status removeAll(const Path& path) noexcept {
    if (path.empty()) {
        return Status(ErrorCode::InvalidArgument, "empty path");
    }
    // Only a real directory is emptied: a link to a directory is removed as a link, so nothing
    // outside the tree being removed is ever touched.
    if (isOwnDirectory(path)) {
        Vector<DirectoryEntry> entries;
        CY_TRY(listDirectory(path, entries));
        for (const DirectoryEntry& entry : entries) {
            CY_TRY(removeAll(path / entry.name.view()));
        }
    }
    const Status removed = removeOne(path, true);
    return removed.code() == ErrorCode::NotFound ? Status::success() : removed;
}

Status rename(const Path& from, const Path& to) noexcept {
    if (from.empty() || to.empty()) {
        return Status(ErrorCode::InvalidArgument, "empty path");
    }
#if CYSOKL_OS_WINDOWS
    NativePath source;
    NativePath target;
    toNative(from, source);
    toNative(to, target);
    for (u32 attempt = 0;; ++attempt) {
        if (::MoveFileExW(source.data(), target.data(),
                          MOVEFILE_REPLACE_EXISTING | MOVEFILE_COPY_ALLOWED | MOVEFILE_WRITE_THROUGH) != 0) {
            break;
        }
        const DWORD error = ::GetLastError();
        if (isTransient(error) && waitBeforeRetry(attempt)) {
            continue;
        }
        return systemError(error, "cannot rename");
    }
#else
    if (::rename(from.c_str(), to.c_str()) != 0) {
        return systemError(errno, "cannot rename");
    }
#endif
    return Status::success();
}

#if !CYSOKL_OS_WINDOWS
namespace {

/// copyFile(), once the source is open.
[[nodiscard]] Status copyOpened(int source, const Path& to) noexcept {
    struct stat sourceInfo {};
    struct stat targetInfo {};
    if (::fstat(source, &sourceInfo) != 0) {
        return systemError(errno, "cannot read the file information");
    }
    if (S_ISDIR(sourceInfo.st_mode)) {
        return Status(ErrorCode::InvalidArgument, "the path is a directory");
    }
    // Opening the destination for writing empties it: when both names lead to one file (the same
    // path, a link), the source was emptied before a byte of it was read. Windows refuses that
    // copy too.
    if (::stat(to.c_str(), &targetInfo) == 0 && sameIdentity(sourceInfo, targetInfo)) {
        return Status(ErrorCode::InvalidArgument, "the source and the destination are the same file");
    }
    // The copy has the permissions of the source (a script stays executable, a private file stays
    // private), from its creation on: nobody can open it in between.
    const bool regular = S_ISREG(sourceInfo.st_mode);
    const auto permissions = static_cast<mode_t>(regular ? sourceInfo.st_mode & 0777 : 0644);
    const int target = openDescriptor(to, O_WRONLY | O_CREAT | O_TRUNC, static_cast<mode_t>(permissions | S_IWUSR));
    if (target < 0) {
        return systemError(errno, "cannot open the file");
    }
    const bool known = ::fstat(target, &targetInfo) == 0;
    const bool ownFile = known && S_ISREG(targetInfo.st_mode); // not a device, a pipe...
    if (regular && ownFile) {
        // An existing file, or one the process's umask restricted. Some file systems have no
        // permissions (FAT): the copy is good all the same.
        static_cast<void>(::fchmod(target, permissions));
    }
    Status status = copyContent(source, target);
    if (::close(target) != 0 && status.ok()) {
        status = systemError(errno, "cannot close the file");
    }
    if (status.failed() && ownFile) {
        // Half a file looks like a whole one: it goes away. Only the file that was written does; a
        // link to it, or what may have taken its name since, stays.
        struct stat named {};
        if (::lstat(to.c_str(), &named) == 0 && sameIdentity(named, targetInfo)) {
            ::unlink(to.c_str());
        }
    }
    return status;
}

} // namespace
#endif

Status copyFile(const Path& from, const Path& to, bool overwrite) noexcept {
    if (from.empty() || to.empty()) {
        return Status(ErrorCode::InvalidArgument, "empty path");
    }
#if CYSOKL_OS_WINDOWS
    NativePath source;
    NativePath target;
    toNative(from, source);
    toNative(to, target);
    if (::CopyFileW(source.data(), target.data(), overwrite ? FALSE : TRUE) == 0) {
        return systemError(::GetLastError(), "cannot copy the file");
    }
    return Status::success();
#else
    if (!overwrite && exists(to)) {
        return Status(ErrorCode::AlreadyExists, "the destination exists");
    }
    const int source = openDescriptor(from, O_RDONLY, 0);
    if (source < 0) {
        return systemError(errno, "cannot open the file");
    }
    const Status status = copyOpened(source, to);
    ::close(source);
    return status;
#endif
}

// ---------------------------------------------------------------------------------------------
// Whole files
// ---------------------------------------------------------------------------------------------
namespace {

template <typename Buffer>
[[nodiscard]] Status readWhole(const Path& path, Buffer& buffer) noexcept {
    buffer.clear();
    File file;
    CY_TRY(file.open(path, OpenMode::Read));
    CY_TRY_ASSIGN(const u64 size, file.size());
    if (size > static_cast<u64>(static_cast<usize>(-1) / 2)) {
        return Status(ErrorCode::OutOfRange, "the file does not fit in memory");
    }
    buffer.resize(static_cast<usize>(size));
    if (size != 0) {
        CY_TRY(file.readExact(Span<u8>(reinterpret_cast<u8*>(buffer.data()), static_cast<usize>(size))));
    }
    return file.close();
}

} // namespace

Status readFile(const Path& path, Vector<u8>& bytes) noexcept { return readWhole(path, bytes); }

Status readTextFile(const Path& path, String& text) noexcept { return readWhole(path, text); }

Status writeFile(const Path& path, Span<const u8> bytes) noexcept {
    File file;
    CY_TRY(file.open(path, OpenMode::Write));
    CY_TRY(file.writeAll(bytes));
    return file.close();
}

Status writeFileAtomic(const Path& path, Span<const u8> bytes) noexcept {
    if (path.empty()) {
        return Status(ErrorCode::InvalidArgument, "empty path");
    }
    // The temporary file sits beside the destination: a rename within one directory is one step.
    const String name = String::format("%s.%llx-%u.tmp", path.c_str(),
                                       static_cast<unsigned long long>(currentProcessId()),
                                       gTemporaryCounter.fetch_add(1, std::memory_order_relaxed));
    const Path temporary(name.view());
#if !CYSOKL_OS_WINDOWS
    // A file that is replaced gives its permissions to the new one, from its creation on: what is
    // private is never readable by others, not even beside its destination.
    struct stat replaced {};
    const bool replaces = ::stat(path.c_str(), &replaced) == 0 && S_ISREG(replaced.st_mode);
    const auto permissions = static_cast<mode_t>(replaced.st_mode & 0777);
    if (replaces) {
        const int created =
            openDescriptor(temporary, O_WRONLY | O_CREAT | O_EXCL, static_cast<mode_t>(permissions | S_IWUSR));
        if (created >= 0) {
            ::close(created);
        } // else open() below fails too, and tells why
    }
#endif
    Status status;
    {
        File file;
        status = file.open(temporary, OpenMode::Write);
        if (status.ok()) {
            status = file.writeAll(bytes);
        }
        if (status.ok()) {
            status = file.flush();
        }
        const Status closed = file.close();
        if (status.ok()) {
            status = closed;
        }
    }
#if !CYSOKL_OS_WINDOWS
    if (status.ok() && replaces) {
        static_cast<void>(::chmod(temporary.c_str(), permissions)); // what the umask or S_IWUSR changed
    }
#endif
    if (status.ok()) {
        status = rename(temporary, path);
    }
    if (status.failed()) {
        static_cast<void>(remove(temporary));
    }
    return status;
}

// ---------------------------------------------------------------------------------------------
// Well-known places
// ---------------------------------------------------------------------------------------------
Path executablePath() noexcept {
#if CYSOKL_OS_WINDOWS
    SmallVector<wchar_t, 512> buffer;
    buffer.resize(512);
    for (;;) {
        const DWORD written = ::GetModuleFileNameW(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
        if (written == 0) {
            return {};
        }
        if (written < buffer.size()) {
            return Path(fromWide(std::wstring_view(buffer.data(), written)).view());
        }
        buffer.resize(buffer.size() * 2);
    }
#elif CYSOKL_OS_APPLE
    char buffer[4096];
    uint32_t size = sizeof(buffer);
    return ::_NSGetExecutablePath(buffer, &size) == 0 ? Path(buffer).normalized() : Path();
#else
    char buffer[4096];
    const ssize_t length = ::readlink("/proc/self/exe", buffer, sizeof(buffer) - 1);
    return length > 0 ? Path(std::string_view(buffer, static_cast<usize>(length))) : Path();
#endif
}

Path currentDirectory() noexcept {
#if CYSOKL_OS_WINDOWS
    SmallVector<wchar_t, 512> buffer;
    const DWORD needed = ::GetCurrentDirectoryW(0, nullptr);
    if (needed == 0) {
        return {};
    }
    buffer.resize(needed);
    const DWORD written = ::GetCurrentDirectoryW(needed, buffer.data());
    return written == 0 || written >= needed ? Path() : Path(fromWide(std::wstring_view(buffer.data(), written)).view());
#else
    char buffer[4096];
    return ::getcwd(buffer, sizeof(buffer)) != nullptr ? Path(buffer) : Path();
#endif
}

Path temporaryDirectory() noexcept {
#if CYSOKL_OS_WINDOWS
    wchar_t buffer[MAX_PATH + 2];
    const DWORD written = ::GetTempPathW(MAX_PATH + 2, buffer);
    return written == 0 || written > MAX_PATH + 1 ? Path() : Path(fromWide(std::wstring_view(buffer, written)).view());
#else
    const char* configured = std::getenv("TMPDIR");
    return Path(configured != nullptr && configured[0] != '\0' ? configured : "/tmp");
#endif
}

Path absolute(const Path& path) noexcept {
    if (path.empty()) {
        return {};
    }
    return path.isAbsolute() ? path.normalized() : (currentDirectory() / path.view()).normalized();
}

// ---------------------------------------------------------------------------------------------
// File
// ---------------------------------------------------------------------------------------------
Status File::open(const Path& path, OpenMode mode) noexcept {
    static_cast<void>(close());
    if (path.empty()) {
        return Status(ErrorCode::InvalidArgument, "empty path");
    }
#if CYSOKL_OS_WINDOWS
    DWORD access = GENERIC_READ;
    DWORD creation = OPEN_EXISTING;
    DWORD sharing = FILE_SHARE_READ;
    switch (mode) {
        case OpenMode::Read:
            sharing = FILE_SHARE_READ | FILE_SHARE_WRITE; // reading a file someone else is writing is fine
            break;
        case OpenMode::Write:
            access = GENERIC_WRITE;
            creation = CREATE_ALWAYS;
            break;
        case OpenMode::Append:
            access = FILE_APPEND_DATA;
            creation = OPEN_ALWAYS;
            break;
        case OpenMode::ReadWrite:
            access = GENERIC_READ | GENERIC_WRITE;
            break;
    }
    NativePath native;
    toNative(path, native);
    const HANDLE handle =
        ::CreateFileW(native.data(), access, sharing, nullptr, creation, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        return systemError(::GetLastError(), "cannot open the file");
    }
    native_ = reinterpret_cast<iptr>(handle);
#else
    int flags = O_RDONLY;
    switch (mode) {
        case OpenMode::Read:      flags = O_RDONLY; break;
        case OpenMode::Write:     flags = O_WRONLY | O_CREAT | O_TRUNC; break;
        case OpenMode::Append:    flags = O_WRONLY | O_CREAT | O_APPEND; break;
        case OpenMode::ReadWrite: flags = O_RDWR; break;
    }
    const int descriptor = openDescriptor(path, flags, 0644);
    if (descriptor < 0) {
        return systemError(errno, "cannot open the file");
    }
    // A directory opens for reading on POSIX: refuse it here, as Windows does.
    struct stat info {};
    if (::fstat(descriptor, &info) == 0 && S_ISDIR(info.st_mode)) {
        ::close(descriptor);
        return Status(ErrorCode::InvalidArgument, "the path is a directory");
    }
    native_ = descriptor;
#endif
    return Status::success();
}

Status File::close() noexcept {
    if (native_ == kClosed) {
        return Status::success();
    }
    const iptr native = native_;
    native_ = kClosed;
#if CYSOKL_OS_WINDOWS
    return ::CloseHandle(handleOf(native)) != 0 ? Status::success() : systemError(::GetLastError(), "cannot close the file");
#else
    return ::close(descriptorOf(native)) == 0 ? Status::success() : systemError(errno, "cannot close the file");
#endif
}

Result<usize> File::read(Span<u8> buffer) noexcept {
    if (native_ == kClosed) {
        return Status(ErrorCode::InvalidState, "the file is not open");
    }
    const usize wanted = buffer.size() < kMaxTransfer ? buffer.size() : kMaxTransfer;
    if (wanted == 0) {
        return usize(0);
    }
#if CYSOKL_OS_WINDOWS
    DWORD done = 0;
    if (::ReadFile(handleOf(native_), buffer.data(), static_cast<DWORD>(wanted), &done, nullptr) == 0) {
        return systemError(::GetLastError(), "cannot read the file");
    }
    return static_cast<usize>(done);
#else
    ssize_t done = 0;
    do {
        done = ::read(descriptorOf(native_), buffer.data(), wanted);
    } while (done < 0 && errno == EINTR);
    if (done < 0) {
        return systemError(errno, "cannot read the file");
    }
    return static_cast<usize>(done);
#endif
}

Result<usize> File::write(Span<const u8> bytes) noexcept {
    if (native_ == kClosed) {
        return Status(ErrorCode::InvalidState, "the file is not open");
    }
    const usize wanted = bytes.size() < kMaxTransfer ? bytes.size() : kMaxTransfer;
    if (wanted == 0) {
        return usize(0);
    }
#if CYSOKL_OS_WINDOWS
    DWORD done = 0;
    if (::WriteFile(handleOf(native_), bytes.data(), static_cast<DWORD>(wanted), &done, nullptr) == 0) {
        return systemError(::GetLastError(), "cannot write the file");
    }
    return static_cast<usize>(done);
#else
    ssize_t done = 0;
    do {
        done = ::write(descriptorOf(native_), bytes.data(), wanted);
    } while (done < 0 && errno == EINTR);
    if (done < 0) {
        return systemError(errno, "cannot write the file");
    }
    return static_cast<usize>(done);
#endif
}

Status File::readExact(Span<u8> buffer) noexcept {
    usize done = 0;
    while (done < buffer.size()) {
        CY_TRY_ASSIGN(const usize count, read(buffer.subspan(done)));
        if (count == 0) {
            return Status(ErrorCode::OutOfRange, "the file ends before the requested size");
        }
        done += count;
    }
    return Status::success();
}

Status File::writeAll(Span<const u8> bytes) noexcept {
    usize done = 0;
    while (done < bytes.size()) {
        CY_TRY_ASSIGN(const usize count, write(bytes.subspan(done)));
        if (count == 0) {
            return Status(ErrorCode::IoError, "the system wrote nothing");
        }
        done += count;
    }
    return Status::success();
}

Result<u64> File::size() noexcept {
    if (native_ == kClosed) {
        return Status(ErrorCode::InvalidState, "the file is not open");
    }
#if CYSOKL_OS_WINDOWS
    LARGE_INTEGER value{};
    if (::GetFileSizeEx(handleOf(native_), &value) == 0) {
        return systemError(::GetLastError(), "cannot read the file size");
    }
    return static_cast<u64>(value.QuadPart);
#else
    struct stat info {};
    if (::fstat(descriptorOf(native_), &info) != 0) {
        return systemError(errno, "cannot read the file size");
    }
    return static_cast<u64>(info.st_size);
#endif
}

Result<u64> File::position() noexcept {
    if (native_ == kClosed) {
        return Status(ErrorCode::InvalidState, "the file is not open");
    }
#if CYSOKL_OS_WINDOWS
    LARGE_INTEGER zero{};
    LARGE_INTEGER value{};
    if (::SetFilePointerEx(handleOf(native_), zero, &value, FILE_CURRENT) == 0) {
        return systemError(::GetLastError(), "cannot read the file position");
    }
    return static_cast<u64>(value.QuadPart);
#else
    const off_t value = ::lseek(descriptorOf(native_), 0, SEEK_CUR);
    if (value < 0) {
        return systemError(errno, "cannot read the file position");
    }
    return static_cast<u64>(value);
#endif
}

Status File::seek(u64 offset) noexcept {
    if (native_ == kClosed) {
        return Status(ErrorCode::InvalidState, "the file is not open");
    }
    if (offset > static_cast<u64>(0x7FFFFFFFFFFFFFFFLL)) {
        return Status(ErrorCode::OutOfRange, "file offset too large");
    }
#if CYSOKL_OS_WINDOWS
    LARGE_INTEGER target{};
    target.QuadPart = static_cast<LONGLONG>(offset);
    if (::SetFilePointerEx(handleOf(native_), target, nullptr, FILE_BEGIN) == 0) {
        return systemError(::GetLastError(), "cannot move in the file");
    }
#else
    if (::lseek(descriptorOf(native_), static_cast<off_t>(offset), SEEK_SET) < 0) {
        return systemError(errno, "cannot move in the file");
    }
#endif
    return Status::success();
}

Status File::flush() noexcept {
    if (native_ == kClosed) {
        return Status(ErrorCode::InvalidState, "the file is not open");
    }
#if CYSOKL_OS_WINDOWS
    return ::FlushFileBuffers(handleOf(native_)) != 0 ? Status::success()
                                                       : systemError(::GetLastError(), "cannot flush the file");
#else
    return ::fsync(descriptorOf(native_)) == 0 ? Status::success() : systemError(errno, "cannot flush the file");
#endif
}

} // namespace cysokl::fs
