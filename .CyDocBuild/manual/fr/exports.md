---
id: exports
title: Enregistrer les images et les passes
description: Retrouver les captures, conserver un EXR et reproduire une image dans PowerShell.
section: RayXel
order: 3
sourceRevision: 2
---

## Depuis la visionneuse {#viewer}

Appuyez sur **S** pour écrire `rayxel_capture.exr`, `rayxel_capture.hdr` et `rayxel_capture.ppm` dans `%LOCALAPPDATA%\RayXel` après installation, dans `UserData/data` en version portable ou dans le dossier de travail pour une compilation locale. Les préréglages personnels sont dans le sous-dossier `mods` correspondant. Copiez ou renommez les fichiers avant d’appuyer de nouveau sur **S**. Le séparateur de comparaison reste à l’écran. La commande de capture PNG de CyNDL utilise `captures/CyNDL/`.

Pour le compositing, ouvrez l’EXR multicouche. Commencez par Combined et comparez RawCombined si disponible. Les guides dépendent du pipeline. Vérifiez l’albédo, les normales et la profondeur avant de filtrer un contour.

```image
{"id":"ambre","src":"assets/ambre.png","alt":"Le studio Ambre avec trois flacons réfléchissants et leurs bouchons dorés","controls":"minimal"}
```

## Depuis PowerShell {#cli}

Ces exemples utilisent les sources compilées. Dans le dossier installé ou portable, remplacez `.\build\win64-clang-release\` par `.\` et choisissez un chemin de sortie accessible en écriture, par exemple `preview.png`. La CLI utilise la scène Cornell ou Showcase. Cette commande écrit un PNG de contrôle et un EXR pour le compositing sans les fichiers HDR et PPM supplémentaires.

```powershell
.\build\win64-clang-release\rayxel_cli.exe --scene showcase --preset balanced --width 512 --height 512 --spp 128 --no-hdr --no-ppm --png build/preview.png --exr build/shot.exr
```

Pour les studios, lancez la visionneuse sans fenêtre. Le nombre d’images fixe le nombre d’étapes avant l’enregistrement. Pour comparer deux résultats, changez le mod en conservant la scène et la résolution.

```powershell
.\build\win64-clang-release\rayxel_sandbox.exe --headless --scene jade --mod mods/CyNDOF-PT.rxmod --frames 8 --width 640 --height 360 --png build/jade.png
```
