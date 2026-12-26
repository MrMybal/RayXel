"""Update the library copies in vendor/ from the Cyngine checkouts.

    python scripts/sync_vendor.py            show what would change
    python scripts/sync_vendor.py --apply    copy the committed files
    python scripts/sync_vendor.py --apply cynkp cyndl

The source checkouts are only read: the files come from `git archive HEAD`, so
uncommitted work over there is never copied. The adjustments RayXel needs to
build every library in one CMake project are listed in PATCHES and applied to
the copies. vendor/VERSIONS.txt records the commit of each copy.
"""
import argparse
import io
import os
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor"
BASE = {"CMakeLists.txt", "LICENSE", "README.md", "README.fr.md", "VERSION.md", "VERSION.fr.md",
        "cmake", "include", "shaders", "src", ".gitignore", ".gitattributes", ".clang-format",
        "CMakePresets.json"}
# Folder in vendor/: (repository, extra top level entries)
LIBS = {
    "cynnl": ("CyNNL", {"third_party", "scripts", "bench", ".github", "ROADMAP-0.3.md"}),
    "cyndl": ("CyNDL", {"docs", "tests", "tools"}),
    "cyndof": ("CyNDOF", {"docs", "tests", "tools"}),
    "cynrc": ("CyNRC", {"third_party", "licenses", "THIRD_PARTY_NOTICES.md", "bench", "scripts", ".github",
                        "RAPPORT-CyNNL-0.3.fr.md", "RAPPORT-CyNNL-0.4.fr.md"}),
    "cynpg": ("CyNPG", {"THIRD_PARTY.md", "bench", "scripts", ".github"}),
    "cynvc": ("CyNVC", {"bench", ".github"}),
    "cyncc": ("CyNCC", {"third_party", "bench", ".github"}),
    "cybssrdf": ("CyBSSRDF", {"bench", ".github"}),
    "cynkp": ("CyNKP", set()),
    "cy3dgne": ("Cy3DGNE", {"third_party", "scripts"}),
    "cynfi": ("CyNFI", {"third_party"}),
    "cynm": ("CyNM", set()),
    "cysokl": ("CySokl", {"third_party", "scripts"}),
    "cyskalyr": ("CySkalyr", {"third_party", "scripts"}),
    "cytexyr": ("CyTexyr", {"third_party", "scripts", "cli"}),
}


def guard_import(text, prefix):
    """CyNNL is already a target of this build: add it only when it is missing."""
    head = f"if({prefix}_USE_INSTALLED_CYNNL)\n"
    tail = f"if({prefix}_ENABLE_VULKAN AND NOT TARGET cynnl::vk)"
    if text.count(head) != 1 or text.count(tail) != 1:
        raise ValueError("import block changed")
    return text.replace(head, "if(TARGET cynnl::core)\n    # Provided by RayXel.\nelse" + head)


def replace_once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"expected once: {old!r}")
    return text.replace(old, new)


def drop_program(text, name):
    kept = [line for line in text.splitlines(True) if f"_PROGRAM({name}," not in line]
    if len(kept) != text.count("\n") - 1:
        raise ValueError(f"expected once: {name}")
    return "".join(kept)


def patch_cyskalyr(text):
    text = replace_once(text, "find_package(CySokl 0.4.0 CONFIG REQUIRED)\n",
                        "if(NOT TARGET CySokl::CySokl) # Provided by RayXel.\n"
                        "    find_package(CySokl 0.4.0 CONFIG REQUIRED)\nendif()\n")
    return replace_once(text, "using CySokl ${CySokl_VERSION} (${_cyskalyr_cysokl_type}) from ${CySokl_DIR}\"",
                        "using CySokl (${_cyskalyr_cysokl_type})\"")


PATCHES = {
    "cynrc/cmake/ImportCyNNL.cmake": lambda t: guard_import(t, "CYNRC"),
    "cyncc/cmake/ImportCyNNL.cmake": lambda t: guard_import(t, "CYNCC"),
    "cyskalyr/CMakeLists.txt": patch_cyskalyr,
    # Optional kernels of an inline path that RayXel does not call. slangc needs up to
    # 20 minutes for each, more than all the other shaders together.
    "cynrc/src/vk/programs.inc": lambda t: drop_program(t, "cynrc_inline_eval_coopvec"),
    "cyncc/src/vk/programs.inc": lambda t: drop_program(t, "cyncc_inline_eval_coopvec"),
    # clang-cl warns about /MP, which only the Visual Studio generator needs.
    "cynkp/CMakeLists.txt": lambda t: replace_once(
        t, "PRIVATE /W4 /permissive- /Zc:__cplusplus /MP)", "PRIVATE /W4 /permissive- /Zc:__cplusplus)"),
}


def git(*args, cwd):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, check=True).stdout


def main():
    cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli.add_argument("libs", nargs="*", help="folders of vendor/ (all by default)")
    cli.add_argument("--apply", action="store_true")
    cli.add_argument("--from", dest="source", type=Path,
                     default=Path(os.environ.get("CYNGINE_ROOT", ROOT.parent / "_Cyngine")))
    args = cli.parse_args()
    unknown = set(args.libs) - set(LIBS)
    if unknown:
        sys.exit(f"Unknown libraries: {', '.join(sorted(unknown))}")

    versions_file = VENDOR / "VERSIONS.txt"
    versions = {}
    if versions_file.is_file():
        versions = dict(line.split(maxsplit=1) for line in versions_file.read_text("utf-8").splitlines()
                        if line and not line.startswith("#"))
    total = 0
    for name in args.libs or LIBS:
        repo, extra = LIBS[name]
        source, target = args.source / repo, VENDOR / name
        commit = git("log", "-1", "--format=%H %cs", cwd=source).decode().strip()
        archive = tarfile.open(fileobj=io.BytesIO(git("-c", "core.autocrlf=false", "archive", "HEAD", cwd=source)))
        keep = BASE | extra
        files = {}
        for member in archive.getmembers():
            if member.isfile() and member.name.split("/")[0] in keep:
                data = archive.extractfile(member).read()
                patch = PATCHES.get(f"{name}/{member.name}")
                if patch:
                    data = patch(data.decode("utf-8").replace("\r\n", "\n")).encode("utf-8")
                files[member.name] = data
        # Only files known to git or untracked are replaced. Ignored outputs stay.
        present = set()
        if target.is_dir():
            listed = git("ls-files", "-z", "--cached", "--others", "--exclude-standard", ".", cwd=target)
            present = {p for p in listed.decode("utf-8").split("\0") if p and (target / p).is_file()}
        same = {p for p in present & set(files)
                if (target / p).read_bytes().replace(b"\r\n", b"\n") == files[p].replace(b"\r\n", b"\n")}
        added, changed, removed = set(files) - present, (present & set(files)) - same, present - set(files)
        total += len(added) + len(changed) + len(removed)
        print(f"{name:9} {commit[:9]} {commit[-10:]}  +{len(added)} ~{len(changed)} -{len(removed)}")
        for mark, paths in (("+", added), ("~", changed), ("-", removed)):
            for path in sorted(paths)[:0 if args.apply else 8]:
                print(f"    {mark} {path}")
        if args.apply:
            for path in added | changed:
                (target / path).parent.mkdir(parents=True, exist_ok=True)
                (target / path).write_bytes(files[path])
            for path in removed:
                (target / path).unlink()
            versions[name] = f"{repo} {commit}"
    if args.apply:
        body = "".join(f"{name} {versions[name]}\n" for name in sorted(versions))
        versions_file.write_text("# Commits copied by scripts/sync_vendor.py: folder, repository, commit, date.\n"
                                 + body, "utf-8", newline="\n")
    elif total:
        print("Nothing written. Add --apply to copy.")


if __name__ == "__main__":
    main()
