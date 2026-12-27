---
id: blender
title: Blender
description: Install the extension, preview the scene and render the active camera.
section: RayXel
order: 4
revision: 2
---

## Install the extension {#install}

Use Blender 4.3 or later on Windows x64. Download the [Blender 0.4.0 ZIP](https://github.com/MrMybal/RayXel/releases/download/v0.2.0/RayXel-Blender-Win64.zip). Close existing RayXel sessions and replace the entire extension. World export needs the worker that accompanies this version.

To build the ZIP yourself, after [building the engine](doc:overview#start), run the packaging command from the project root with Python 3.

```powershell
python scripts/package_plugins.py --blender
```

In **Edit → Preferences → Extensions**, use **Install from Disk** in the top-right menu. Select `RayXel-Blender-Win64.zip` intact, enable the extension and choose **RayXel** in Render Properties.

## Render a camera {#camera}

1. Select a perspective camera with zero shift, square pixels and no render region. Start with a simple Principled BSDF and a light.
2. Enter **Rendered** shading in a perspective view. Reduce the preview percentage if navigation slows down. Each rendered view has a separate GPU session.
3. Set depth of field in RayXel's render properties. Pick the focus object or distance on the active camera. The RayXel selector controls the effect independently of Blender's native checkbox.
4. Press **F12** for the active camera. In **Render Result**, choose **Image → Save As**. Use **Esc** to interrupt rendering.

The extension reads evaluated meshes, instances, per-face materials and simple shader inputs. For a missing texture, connect the image directly to Base Color. Complex node networks can produce a different result.

To light the scene with an HDRI, connect an equirectangular **Environment Texture** directly to the **Background** color of the World. Its strength is used, and a **Mapping** node can turn it around the vertical axis. Images wider than 4096 pixels are reduced to that width. Any other World setup, such as a procedural sky or a mirror ball, lights the scene with a plain color.

Check lamp brightness when opening an older scene. RayXel now takes the unit scale into account. Glass also uses the base color for its tint.
