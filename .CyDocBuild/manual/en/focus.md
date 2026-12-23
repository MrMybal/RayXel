---
id: focus
title: Focus and bokeh
description: Move the focal plane and compare physical and neural blur.
section: RayXel
parent: overview
order: 2
revision: 2
---

## Choose the subject {#target}

Open the Focus scene with **Page Down**. In **Image → Profondeur de champ**, choose a focus target or a fixed distance. Start with the foreground. Switch to the back subject without moving the camera. Lower the f-number for a wider blur and wait for the history to rebuild after each change.

```image
{"id":"focus","src":"assets/focus.png","alt":"A sharp green pawn in front of defocused black and gold pawns and round highlights","controls":"minimal"}
```

## Choose how to blur {#modes}

- **Off** keeps the scene sharp at every distance. Use it as a reference.
- **Physical** samples the aperture during tracing. The raw pass already contains the blur. Increase samples per pixel (spp) if the edges sparkle.
- **Realtime** applies depth-based blur to Combined. Check fine silhouettes against the sharp raw pass.
- **CyNDOF RT** processes the reconstructed image. Load **Préréglages → CyNDOF-RT** for ReSTIR PT with CyNKP 2×. This mode also works with CyNDL.
- **CyNDOF PT** uses Wavefront at native resolution. Loading **Préréglages → CyNDOF-PT** starts at 2 spp and turns off CyNKP, CyNFI, Cy3DGNE and OIDN. Selecting ReSTIR or CyNDL returns the effect to RT.

## Inspect the result {#inspect}

Use **CyNDOF / diagnostic → Avant / après** to compare the reference on the left and reconstruction on the right. In **CyNDOF / optique**, try 1, 2 or 4 lens samples at Full HD. The limit is 2 at QHD and 1 at 4K. CyNDOF is experimental. Watch for noise in the sharp region and halos around glass.
