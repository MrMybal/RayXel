---
id: pipelines
title: Compare render modes
description: Choose a pipeline, adjust its modules and read the performance counters.
section: RayXel
parent: overview
order: 1
revision: 3
---

## Pick a starting point {#choose}

| Goal | Start here | What to watch |
| --- | --- | --- |
| Still image | **Préréglages**, then **Équilibré** or **Qualité** | Wavefront accumulates samples. Let the camera settle before judging OIDN. |
| Explore the lighting | **Rendu**, then ReSTIR DI/GI or ReSTIR PT | Compare the first frame and the stable view. Both reuse samples across pixels and frames. |
| Try a learned scene representation | `RayXel-CyNDL-Jeu.cmd` | Watch how the lighting changes as the probes update. Adjust the sample budget in **CyNDL**. |
| Experiment with neural caches | **Préréglages → Neural-Lab** | Test one module at a time against the same Wavefront framing. |

A preset loads a set of defaults. A mod is a text file with a `.rxmod` extension that selects a preset and overrides individual settings. Load the preset first, adjust **Modules neuronaux** and **Débruitage**, then use **Préréglages → Enregistrer les réglages actuels** to keep the result. A grey entry indicates an incompatible pipeline or dependency.

## Light a scene with an HDRI {#hdri}

With a high-contrast [Blender World](doc:blender#camera), Wavefront, ReSTIR PT and ReSTIR DI/GI sample bright regions such as the sun directly. Compare shadows at the same sample count. This can reduce noise while increasing frame time, especially with ReSTIR PT. Low-contrast skies skip this extra sampling. For light passing through thin surfaces, compare DI/GI against Wavefront as DI/GI can still look darker.

## Compare the same frame {#compare}

Start `RayXel-Live.cmd` for ReSTIR PT with CyNKP. **Tab** places raw pixels on the left and processed pixels on the right. Drag the divider with the right button. **F7** shows the raw view and **1** the processed result. With 2× reconstruction, each axis of the traced grid has half the displayed resolution.

Use **K** to switch CyNKP, **M** for its fast mode and **U** for 2× reconstruction when available. Cy3DGNE enhances detail. CyNFI inserts intermediate frames during normal playback. Leave split view to see them.

**Affichage** shows the lighting and surface passes. **Image** sets the tone mapping and the exposure. These changes apply at once, even while paused, and do not restart a finished image.

## Try the trained models {#learned}

**CyNDL → Départ du profil Jeu** selects a blank network, a decoder trained on other scenes, or the weights supplied for Sponza and Jungle. Correction with traced paths brings the image closer to path tracing and traces more rays per frame.

The **Matériaux neuronaux** scene shows a CyNM car paint, velvet, brushed metal and woven cloth. View it with **Path tracing progressif**. ReSTIR and CyNDL replace these materials with an OpenPBR approximation.

## Read the title bar {#time}

**F11** toggles the counters. Milliseconds measure one render step including processing. FPS counts presented frames, including waits. With CyNFI the rate in parentheses counts rendered frames. **F9** toggles the 30-frame render limit. **Space** pauses. A finished still shows its total time and zero FPS while idle.

Keep the camera, resolution and sample count fixed. Close other GPU workloads before comparing timings. Changing a setting can clear the temporal history.
