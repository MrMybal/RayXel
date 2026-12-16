"""Build an independent Cycles comparison for the built-in Showcase scene.

Run in background Blender with --factory-startup --python scripts/cycles_reference.py.
Uses a new, unsaved scene. The materials approximate RayXel OpenPBR with Principled.
"""
import json
import struct
import math
from statistics import median
from time import perf_counter
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector


def position(p):
    return p[0], -p[2], p[1]


def material(name, color, roughness, **props):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    inputs = m.node_tree.nodes["Principled BSDF"].inputs
    inputs["Base Color"].default_value = (*color, 1)
    inputs["Roughness"].default_value = roughness
    for key, value in props.items():
        inputs[key.replace("_", " ")].default_value = value
    return m


def add(name, data, p):
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    obj.location = position(p)
    return obj


def shape(name, p, half, mat, yaw=0):
    mesh = bpy.data.meshes.new(name)
    bm = bmesh.new()
    if isinstance(half, tuple):
        if half[1] == 0:
            bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=1)
        else:
            bmesh.ops.create_cube(bm, size=2)
        scale = (half[0], half[2], half[1] or 1)
    else:
        bmesh.ops.create_uvsphere(bm, u_segments=64, v_segments=32, radius=half)
        for f in bm.faces:
            f.smooth = True
        scale = (1, 1, 1)
    bm.to_mesh(mesh)
    bm.free()
    obj = add(name, mesh, p)
    obj.scale = scale
    obj.rotation_euler.z = yaw
    mesh.materials.append(mat)
    return obj


scene = bpy.data.scenes.new("RayXel Showcase Reference")
scene.render.engine = "CYCLES"
scene.render.use_persistent_data = True
scene.cycles.sample_clamp_indirect = 10
scene.cycles.denoising_prefilter = "ACCURATE"
scene.cycles.denoising_quality = "HIGH"
scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
scene.cycles.denoising_use_gpu = True
scene.cycles.use_adaptive_sampling = False
scene.cycles.use_denoising = True
scene.cycles.denoiser = "OPENIMAGEDENOISE"
scene.cycles.max_bounces = 12
scene.cycles.diffuse_bounces = 12
scene.cycles.glossy_bounces = 12
scene.cycles.transmission_bounces = 12
scene.render.resolution_x = scene.render.resolution_y = 512
scene.render.resolution_percentage = 100
scene.view_settings.view_transform = "AgX"
prefs = bpy.context.preferences.addons["cycles"].preferences
gpu = ""
for backend in ("OPTIX", "CUDA"):
    devices = prefs.get_devices_for_type(backend)
    if any(d.type == backend for d in devices):
        prefs.compute_device_type = backend
        for d in devices:
            d.use = d.type == backend and not gpu
            if d.use:
                gpu = d.name
        scene.cycles.device = "GPU"
        break
if not gpu:
    backend = "CPU"
    scene.cycles.denoising_use_gpu = False

scene.world = bpy.data.worlds.new("Studio")
scene.world.color = (.025, .025, .03)
white = material("Wall", (.73, .72, .70), .85, Specular_IOR_Level=.125)
red = material("Red", (.65, .065, .05), .85, Specular_IOR_Level=.1)
green = material("Green", (.12, .45, .15), .85, Specular_IOR_Level=.1)
gold = material("Gold", (.95, .76, .36), .16, Metallic=1)
blue = material("Ceramic", (.20, .38, .65), .45, Coat_Weight=1, Coat_Roughness=.06)
glass = material("Glass", (1, 1, 1), .02, IOR=1.52, Transmission_Weight=1)
sigma = [-math.log(x) / .25 for x in (.92, .98, .96)]
volume = glass.node_tree.nodes.new("ShaderNodeVolumeAbsorption")
volume.inputs["Color"].default_value = (*(1-x for x in sigma), 1)
volume.inputs["Density"].default_value = 1
glass.node_tree.links.new(volume.outputs[0], glass.node_tree.nodes["Material Output"].inputs["Volume"])
wax = material("Wax", (.92, .56, .34), .25, IOR=1.44, Specular_IOR_Level=.3,
               Subsurface_Weight=.9, Subsurface_Radius=(1,.58,.28), Subsurface_Scale=.045)
shape("Floor", (0,-.01,0), (1,.01,1), white)
shape("Ceiling", (0,2.01,0), (1,.01,1), white)
shape("Back", (0,1,-1.01), (1,1,.01), white)
shape("Left", (-1.01,1,0), (.01,1,1), red)
shape("Right", (1.01,1,0), (.01,1,1), green)
shape("Tall", (-.36,.6,-.32), (.30,.60,.30), gold, .34)
shape("Short", (.38,.28,.20), (.28,.28,.28), blue, -.32)
shape("Glass", (.38,.80,.20), .24, glass)
shape("Wax", (-.38,.20,.42), .20, wax)
panel = bpy.data.materials.new("Panel")
panel.use_nodes = True
nodes = panel.node_tree.nodes
em = nodes.new("ShaderNodeEmission")
em.inputs["Color"].default_value = (1,.92,.78,1)
em.inputs["Strength"].default_value = 18
side = nodes.new("ShaderNodeNewGeometry")
mix = nodes.new("ShaderNodeMixShader")
panel.node_tree.links.new(side.outputs["Backfacing"], mix.inputs[0])
panel.node_tree.links.new(nodes.new("ShaderNodeBsdfTransparent").outputs[0], mix.inputs[1])
panel.node_tree.links.new(em.outputs[0], mix.inputs[2])
panel.node_tree.links.new(mix.outputs[0], nodes["Material Output"].inputs["Surface"])
shape("Panel", (0,1.985,0), (.32,0,.32), panel)
point = bpy.data.lights.new("Rim", "POINT")
point.energy = 4 * math.pi * 1.8
point.color = (1,.88,.72)
point.shadow_soft_size = .02
add("Rim", point, (-.40,.28,.08))
cam = add("Camera", bpy.data.cameras.new("Front"), (0,1,3.35))
cam.data.angle = math.radians(39)
cam.rotation_euler = (Vector(position((0,.96,0))) - cam.location).to_track_quat("-Z","Y").to_euler()
scene.camera = cam
out = Path(__file__).resolve().parents[1] / "build"
out.mkdir(exist_ok=True)
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
result = dict(renderer=scene.render.engine, version=bpy.app.version_string,
              device=backend, gpu=gpu, denoise_gpu=scene.cycles.denoising_use_gpu,
              clamp=scene.cycles.sample_clamp_indirect, timings={})


def render(spp):
    scene.cycles.samples = spp
    scene.update_tag()
    start = perf_counter()
    status = bpy.ops.render.render(scene=scene.name)
    elapsed = (perf_counter() - start) * 1000
    if "FINISHED" not in status:
        raise RuntimeError(status)
    return round(elapsed, 2)


def check_samples(path, expected):
    with path.open("rb") as file:
        file.read(8)
        while header := file.read(8):
            size, kind = struct.unpack(">I4s", header)
            chunk = file.read(size)
            file.read(4)
            if kind == b"tEXt" and chunk.startswith(b"cycles.ViewLayer.samples\0"):
                actual = int(chunk.split(b"\0")[1])
                if actual != expected:
                    raise RuntimeError(f"Cycles rendered {actual} instead of {expected}")
                return
    raise RuntimeError("Missing Cycles sample count")


# Rebuild the persistent graph at each setting, then warm up and measure.
# Some Blender versions otherwise reuse the previous evaluated sample count.
for samples in (64, 128, 512):
    scene.render.use_persistent_data = False
    scene.render.use_persistent_data = True
    warmup = render(samples)
    runs = [render(samples) for _ in range(3)]
    path = out / f"cycles-{samples}.png"
    bpy.data.images["Render Result"].save_render(str(path), scene=scene)
    check_samples(path, samples)
    result["timings"][str(samples)] = dict(ms=runs, median_ms=median(runs), warmup_ms=warmup)
    (out / "cycles-benchmark.json").write_text(json.dumps(result, indent=2))
