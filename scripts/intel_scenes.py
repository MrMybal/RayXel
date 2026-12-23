"""Convert the official Intel samples locally. Never repack or upload the assets."""
import argparse
import io
import json
from pathlib import Path, PurePosixPath
import struct
import shutil
from urllib.parse import unquote
from zipfile import ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "build" / "intel-scenes"
OUT = ROOT / "scenes" / "intel"
NONE = 0xffffffff


class SceneWriter:
    """RXS2 records shared with the editor worker. All distances in metres."""
    def __init__(self, stream, texture_size):
        self.stream = stream
        self.texture_size = texture_size
        self.textures = {}
        self.meshes = []
        self.instances = self.triangles = 0
        self.put("I", 0x32445852)

    def put(self, fmt, *values):
        self.stream.write(struct.pack("<" + fmt, *values))

    def image(self, key, read, srgb=True, mask=None):
        if key is None:
            return NONE
        if (key, srgb, mask) not in self.textures:
            with Image.open(io.BytesIO(read(key))) as source:
                source.thumbnail((self.texture_size, self.texture_size), Image.Resampling.LANCZOS)
                image = source.convert("RGBA")
            if mask:
                with Image.open(io.BytesIO(read(mask))) as opacity:
                    image.putalpha(opacity.convert("L").resize(image.size, Image.Resampling.LANCZOS))
            self.put("4I", 5, *image.size, int(srgb))
            self.stream.write(image.tobytes())
            self.textures[key, srgb, mask] = len(self.textures)
        return self.textures[key, srgb, mask]

    def mesh(self, vertices, indices, masked=False):
        vertices = np.ascontiguousarray(vertices, dtype="<f4")
        indices = np.ascontiguousarray(indices, dtype="<u4").reshape(-1)
        if (vertices.shape[1] != 8 or not np.isfinite(vertices).all() or
                not indices.size or indices.size % 3 or indices.max() >= len(vertices)):
            raise ValueError("Invalid vertex or index array")
        self.put("3I", 7 if masked else 1, len(vertices), indices.size)
        self.stream.write(vertices)
        self.stream.write(indices)
        self.meshes.append(indices.size // 3)
        return len(self.meshes) - 1

    def instance(self, mesh, matrix, color, roughness, metallic=0, albedo=NONE,
                 normal=NONE, orm=NONE, transmission=0, masked=False):
        self.instances += 1
        self.triangles += self.meshes[mesh]
        self.put("3I16f12f3I", 8 if masked else 6, mesh, self.instances, *matrix.T.flatten(),
                 *color, metallic, roughness, 1.5, transmission, 0,
                 0, 0, 0, .1, albedo, normal, orm)

    def sky(self, direction, power, sky):
        direction = np.array(direction) / np.linalg.norm(direction)
        self.put("I3f", 4, *sky)
        self.put("2I18f", 3, 0, 0, 0, 0, *direction, 1, 0, 0, 1, .91, .77,
                 power, .012, 1, 1, .9, .75)

    def finish(self):
        if not self.instances:
            raise ValueError("No visible meshes")
        self.put("I", 0)
        print(f"{len(self.meshes):,} meshes, {self.instances:,} instances, "
              f"{self.triangles:,} triangles, {len(self.textures)} textures")


def transform(node):
    if "matrix" in node:
        return np.array(node["matrix"]).reshape(4, 4).T
    x, y, z, w = node.get("rotation", [0, 0, 0, 1])
    matrix = np.eye(4)
    matrix[:3, :3] = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]) * node.get("scale", [1, 1, 1])
    matrix[:3, 3] = node.get("translation", [0, 0, 0])
    return matrix


def sponza(archive, writer):
    path = PurePosixPath(next(p for p in archive.namelist() if p.endswith(".gltf")))
    doc = json.loads(archive.read(str(path)))
    entries = {p.lower(): p for p in archive.namelist()}

    def read(uri):
        return archive.read(entries[str(path.parent / unquote(uri)).lower()])

    binary = read(doc["buffers"][0]["uri"])

    def accessor(index):
        a = doc["accessors"][index]
        view = doc["bufferViews"][a["bufferView"]]
        dtype = np.dtype({5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]])
        components = {"SCALAR": 1, "VEC3": 3, "VEC2": 2}[a["type"]]
        offset = view.get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.ndarray((a["count"], components), dtype, binary, offset,
                          (view.get("byteStride", components*dtype.itemsize), dtype.itemsize))

    def texture(info, srgb=False):
        if not info:
            return NONE
        image = doc["textures"][info["index"]]["source"]
        return writer.image(doc["images"][image]["uri"], read, srgb)

    mesh_ids = {}

    def visit(index, parent):
        node = doc["nodes"][index]
        world = parent @ transform(node)
        if "mesh" in node:
            key = node["mesh"]
            for part, primitive in enumerate(doc["meshes"][key]["primitives"]):
                mat = doc["materials"][primitive["material"]]
                # RXS uses binary cutouts. A 35% dirt overlay never passes its 50% threshold.
                decal = mat.get("alphaMode") == "BLEND"
                pbr = mat["pbrMetallicRoughness"]
                if decal and pbr.get("baseColorFactor", [1]*4)[3] < .5:
                    continue
                if (key, part) not in mesh_ids:
                    attr = primitive["attributes"]
                    vertices = np.column_stack([accessor(attr[k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0")])
                    mesh_ids[key, part] = writer.mesh(vertices, accessor(primitive["indices"]), decal)
                glass = mat.get("name") in {"glass", "lamp_glass_01"}
                color = [.93, .97, 1] if glass else pbr.get("baseColorFactor", [1]*4)[:3]
                writer.instance(mesh_ids[key, part], world, color,
                                pbr.get("roughnessFactor", 1), pbr.get("metallicFactor", 1),
                                texture(pbr.get("baseColorTexture"), True), texture(mat.get("normalTexture")),
                                texture(pbr.get("metallicRoughnessTexture")),
                                .94 if glass else 0, masked=decal)
        for child in node.get("children", []):
            visit(child, world)

    for index in doc["scenes"][doc["scene"]]["nodes"]:
        visit(index, np.eye(4))


def credits(archive, name):
    license_path = next(p for p in archive.namelist() if p.endswith("credits_license.txt"))
    (OUT / (name + "-credits.txt")).write_bytes(archive.read(license_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=["sponza", "jungle"])
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--curtains", type=Path, default=CACHE / "Curtains.zip")
    parser.add_argument("--texture-size", type=int, default=1024, choices=[256, 512, 1024, 2048])
    args = parser.parse_args()
    default = {"sponza": "Sponza.zip", "jungle": "JungleRuins.zip"}[args.scene]
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / (args.scene + ".rxs")
    temp = target.with_suffix(".rxs.tmp")
    with ZipFile(args.archive or CACHE / default) as archive, temp.open("wb") as stream:
        writer = SceneWriter(stream, args.texture_size)
        credits(archive, args.scene)
        if args.scene == "sponza":
            sponza(archive, writer)
            # Sponza is a sun-only bounce test. Keep fixture geometry unlit and
            # explicitly override the default environment with zero radiance.
            writer.sky((.10, -1, .05), 31., (0., 0., 0.))
            # Both versions share identical lighting, geometry and camera up to this point.
            stream.flush()
            base = OUT / "sponza-base.rxs"
            base_temp = base.with_suffix(".rxs.tmp")
            shutil.copyfile(temp, base_temp)
            with base_temp.open("ab") as copy:
                copy.write(struct.pack("<I", 0))
            base_temp.replace(base)
            with ZipFile(args.curtains) as curtains:
                credits(curtains, "curtains")
                sponza(curtains, writer)
        else:
            from intel_jungle import jungle
            jungle(archive, writer, CACHE)
        writer.finish()
    temp.replace(target)
    print(target)


if __name__ == "__main__":
    main()
