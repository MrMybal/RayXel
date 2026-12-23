"""Static, bounded selection of the Intel Jungle Ruins USD scene for RayXel."""
import sys

import numpy as np

# USD centimetres, Z up. Rebase around the pyramid to keep GPU coordinates small.
ORIGIN = np.array([543.70, 809.774, 0.])
EYE = np.array([572.5, 766.5, 1.385])
TO_WORLD = np.array([[.01, 0, 0, -ORIGIN[0]], [0, 0, .01, 0],
                     [0, -.01, 0, ORIGIN[1]], [0, 0, 0, 1]])
# (USD layer, selection radius in metres, maximum number of plant placements)
LAYERS = [
    ("RiverForest", 78, 105), ("RiverSapling", 52, 48), ("RiverSeedling", 35, 510),
    ("Shrub", 45, 600), ("Grass_A", 24, 2300), ("Grass_B", 24, 2300),
    ("Pyramid_Grass_B", 24, 850),
]


def jungle(archive, writer, cache):
    sys.path.insert(0, str(cache / "python"))
    from pxr import Usd, UsdGeom
    root = cache / "JungleRuins" / "USD" / "elements"
    files = {path.lower(): path for path in archive.namelist()}
    for entry in archive.infolist():
        if entry.filename.startswith("JungleRuins/USD/elements/") and entry.filename.endswith((".usd", ".usda")):
            path = cache / entry.filename
            if not path.is_file() or path.stat().st_size != entry.file_size:
                archive.extract(entry, cache)

    def material(prim):
        target = prim.GetRelationship("material:binding").GetTargets()[0]
        shader = prim.GetStage().GetPrimAtPath(target)
        textures = []
        for child in Usd.PrimRange(shader, Usd.TraverseInstanceProxies()):
            attr = child.GetAttribute("inputs:file")
            if attr and attr.Get():
                rel = attr.Get().path.replace("\\", "/").split("textures/")[-1]
                textures.append(files.get(("JungleRuins/textures/" + rel).lower()))

        def find(*patterns):
            return next((t for t in textures if t and any(k in t.lower() for k in patterns)), None)

        base = find("basecolor", "albedo", "_diff")
        opacity = find("opacity")
        water = "river_basecolor" in str(base).lower()
        # The sample uses separate grayscale opacity maps on tree cards.
        return dict(color=(1, 1, 1) if base else (.32, .36, .20),
                    roughness=.085 if water else .72,
                    transmission=.36 if water else 0,
                    albedo=writer.image(base, archive.read, mask=opacity),
                    normal=writer.image(find("_normal"), archive.read, False),
                    masked=bool(opacity))

    def matrix(prim):
        return np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())).T

    def parts(prim, terrain=False):
        mesh = UsdGeom.Mesh(prim)
        pos = np.asarray(mesh.GetPointsAttr().Get())
        counts = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
        vi = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
        normals = np.asarray(mesh.GetNormalsAttr().Get())
        uv = np.asarray(UsdGeom.PrimvarsAPI(prim).GetPrimvar("st").ComputeFlattened())
        if len(vi) != len(normals) or len(vi) != len(uv):
            raise ValueError(f"Expected face-varying normals and UVs for {prim.GetPath()}")
        starts = counts.cumsum() - counts
        groups = [s for s in prim.GetChildren() if s.IsA(UsdGeom.Subset)]
        for sub in groups or [prim]:
            faces = np.asarray(UsdGeom.Subset(sub).GetIndicesAttr().Get()) if groups else np.arange(len(counts))
            if terrain:
                m = TO_WORLD @ matrix(prim)
                points = pos[vi[starts[faces]]] @ m[:3, :3].T + m[:3, 3]
                faces = faces[(np.abs(points[:, 0]) < 105) & (np.abs(points[:, 2]) < 105)]
            if not len(faces):
                continue
            # Fan triangulation retains per-corner UV seams and split normals.
            corners = []
            for k in range(1, int(counts[faces].max()) - 1):
                ids = starts[faces[counts[faces] > k + 1]]
                corners.append(np.column_stack((ids, ids + k, ids + k + 1)))
            ids, indices = np.unique(np.concatenate(corners).ravel(), return_inverse=True)
            data = np.column_stack((pos[vi[ids]], normals[ids], uv[ids, 0], 1 - uv[ids, 1]))
            mat = material(sub)
            yield writer.mesh(data, indices, mat["masked"]), mat

    for layer in ("Terrain/Terrain_Cinematic", "Pyramid/Pyramid", "River/River", "Creek/Creek"):
        stage = Usd.Stage.Open(str(root / (layer + ".usd")))
        for prim in stage.Traverse():
            if prim.IsA(UsdGeom.Mesh):
                for mesh, mat in parts(prim, layer.startswith("Terrain/")):
                    writer.instance(mesh, TO_WORLD @ matrix(prim), **mat)
        print(layer, writer.triangles, flush=True)

    rng = np.random.default_rng(2026)
    for layer, radius, limit in LAYERS:
        stage = Usd.Stage.Open(str(next((root / layer).glob("PI_*.usd"))))
        batches, scores = [], []
        center = ORIGIN if layer == "Pyramid_Grass_B" else EYE
        for prim in stage.Traverse():
            if not prim.IsA(UsdGeom.PointInstancer):
                continue
            pi = UsdGeom.PointInstancer(prim)
            # Each selected Intel layer has one prototype per point instancer.
            if len(pi.GetPrototypesRel().GetTargets()) != 1:
                raise ValueError(f"Unexpected prototype count in {prim.GetPath()}")
            positions = np.asarray(pi.GetPositionsAttr().Get())[:, :2] * .01
            d2 = ((positions - center[:2])**2).sum(axis=1)
            ids = np.flatnonzero(d2 < radius**2)
            if not len(ids):
                continue
            # Reproducible distance-weighted selection, denser near the initial camera.
            scores.append(rng.exponential(size=len(ids)) * (1 + 16*d2[ids]/radius**2))
            batches.append((pi, ids))
        if not scores:
            raise ValueError("No foliage in " + layer)
        chosen = np.argsort(np.concatenate(scores))[:limit]
        prototypes = {}
        offset = 0
        for pi, ids in batches:
            pick = chosen[(chosen >= offset) & (chosen < offset + len(ids))] - offset
            offset += len(ids)
            if not len(pick):
                continue
            # The pyramid layer references the prototypes defined in the Grass_B sublayer.
            if layer == "Pyramid_Grass_B":
                proto = grass_stage.GetPrimAtPath(pi.GetPrototypesRel().GetTargets()[0])
            else:
                proto = stage.GetPrimAtPath(pi.GetPrototypesRel().GetTargets()[0])
            prim = next(p for p in Usd.PrimRange(proto, Usd.TraverseInstanceProxies()) if p.IsA(UsdGeom.Mesh))
            key = prim.GetName()
            if key not in prototypes:
                prototypes[key] = list(parts(prim))
            # Retain USD rotations and nonuniform scales. Share each BLAS across placements.
            time = Usd.TimeCode.Default()
            transforms = pi.ComputeInstanceTransformsAtTime(time, time, UsdGeom.PointInstancer.ExcludeProtoXform)
            selected = np.asarray(transforms)[ids[pick]].transpose(0, 2, 1)
            matrices = TO_WORLD @ matrix(pi) @ selected @ matrix(prim)
            for transform in matrices:
                for mesh, mat in prototypes[key]:
                    writer.instance(mesh, transform, **mat)
        print(layer, len(chosen), "placements", flush=True)
        if layer == "Grass_B":
            grass_stage = stage

    writer.sky((-.35, -1, -.48), 5.0, (.48, .64, .86))
