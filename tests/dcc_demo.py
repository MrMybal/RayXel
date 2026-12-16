"""Create the optional local material test file with factory settings."""
import bpy
import sys
import math
from mathutils import Vector
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root/'build/blender-addon'))
import rayxel
assert bpy.app.background and not bpy.data.filepath
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.preferences.filepaths.save_version = 0
rayxel.register()
scene = bpy.context.scene
scene.name = "RayXel Studio"
scene.render.engine = 'RAYXEL'
scene.rayxel.samples = 96
scene.rayxel.bounces = 8
scene.rayxel.preview = 40
scene.render.resolution_x = 960
scene.render.resolution_y = 540
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = 'PNG'
scene.world = bpy.data.worlds.new("Studio")
scene.world.color = (.08,.09,.13)


def material(name, color, roughness, metal=0, coat=0, glass=0):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1)
    if not m.node_tree:
        m.use_nodes = True
    b = m.node_tree.nodes.get('Principled BSDF')
    for key, val in [('Base Color', m.diffuse_color), ('Metallic', metal), ('Roughness', roughness),
                     ('Coat Weight', coat), ('Transmission Weight', glass)]:
        b.inputs[key].default_value = val
    return m


def shade(obj, m, bevel=0):
    obj.data.materials.append(m)
    if bevel:
        b = obj.modifiers.new('Round edges', 'BEVEL')
        b.width = bevel
        b.segments = 6
        obj.modifiers.new('Surface normals', 'WEIGHTED_NORMAL')
    return obj


def cylinder(x,y,z,r,h,m):
    bpy.ops.mesh.primitive_cylinder_add(vertices=96, radius=r, depth=h, location=(x,y,z+h*.5))
    return shade(bpy.context.object, m, min(.025,h*.2))


def box(x,y,z,a,b,c,m):
    bpy.ops.mesh.primitive_cube_add(size=1,location=(x,y,z))
    obj=bpy.context.object
    obj.dimensions=(a,b,c)
    bpy.ops.object.transform_apply(location=False,rotation=False,scale=True)
    return shade(obj,m,.025)


def sphere(x,y,z,r,m):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=80, ring_count=48, radius=r, location=(x,y,z))
    bpy.ops.object.shade_smooth()
    shade(bpy.context.object,m)


slate=material('Slate',(.04,.066,.085),.39)
shell=material('Ivory porcelain',(.75,.68,.53),.35)
brass=material('Brass',(.86,.43,.12),.21,1)
aqua=material('Jade lacquer',(.018,.28,.21),.24,0,.7)
oxide=material('Burnt sienna',(.56,.105,.041),.6)
crystal=material('Glass',(.96,.97,1),.065,0,0,1)
box(0,0,-.15,30,30,.3,slate)
box(0,3.8,3,28,.25,7,slate)
for i in range(23):
    box(-6.1+i*.265,3.54,2.4,.15,.25,5,slate)
for x,y,h,r,mat in [(-1.5,.4,.48,.72,brass),(.08,.72,1.03,.86,aqua),(1.72,.24,.31,.64,crystal)]:
    cylinder(x,y,0,r+.11,h,shell)
    cylinder(x,y,h-.12,r+.118,.038,brass)
    sphere(x,y,h+r,r,mat)
sphere(-.37,-.92,.43,.43,oxide)
cylinder(.44,-.89,0,.29,.12,brass)
sphere(.44,-.89,.38,.26,shell)
bpy.ops.object.camera_add(location=(3.25,-9.6,4.2))
scene.camera=bpy.context.object
scene.camera.rotation_euler=(Vector((0,.24,1.16))-scene.camera.location).to_track_quat('-Z','Y').to_euler()
scene.camera.data.lens=55
for p,energy,col,w,h in [((-3.8,-3.3,5.7),900,(1,.84,.69),3,3),((2.3,2.6,4.5),780,(.67,.88,1),2.6,1.2),((4.8,-1.7,2.8),175,(1,.94,.87),.6,3)]:
    bpy.ops.object.light_add(type='AREA',location=p)
    obj=bpy.context.object
    obj.rotation_euler=(Vector((0,0,.9))-obj.location).to_track_quat('-Z','Y').to_euler()
    obj.data.shape='RECTANGLE'
    obj.data.energy=energy
    obj.data.color=col
    obj.data.size=w
    obj.data.size_y=h
for a in bpy.context.screen.areas:
    if a.type=='VIEW_3D':
        a.spaces.active.region_3d.view_perspective='CAMERA'
scene.render.filepath="//RayXel-Studio.png"
bpy.ops.wm.save_as_mainfile(filepath=str(root/'dist/RayXel-Studio.blend'))
bpy.ops.render.render(write_still=True)
