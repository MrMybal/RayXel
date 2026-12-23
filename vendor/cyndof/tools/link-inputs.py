from pathlib import Path
build=Path("build/rx")
ninja=(build/"build.ninja").read_text()
link=next(row for row in ninja.splitlines() if row.startswith("  LINK_LIBRARIES = RayXelCore.lib"))
libs=link.split("=",1)[1].split()
Path("build/host-libs.rsp").write_text("\n".join('"'+str(build/lib if (build/lib).is_file() else lib)+'"' for lib in libs))
