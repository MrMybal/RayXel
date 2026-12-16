---
id: overview
title: Premier rendu
description: Compiler la visionneuse et cadrer une première scène de studio.
section: RayXel
order: 0
sourceRevision: 1
---

## Préparer Windows {#requirements}

Utilisez Windows x64, un pilote Vulkan 1.3 et une carte graphique compatible avec les requêtes de rayons (ray queries). Installez les outils C++ x64 de Visual Studio et le SDK Windows. Ajoutez CMake 3.25 ou plus récent, Ninja, clang-cl, lld-link et le compilateur Slang (`slangc`) au PATH.

## Ouvrir le studio Jade {#start}

1. Ouvrez PowerShell dans le dossier contenant `CMakePresets.json` et lancez les deux commandes ci-dessous dans l’ordre. La première compile les shaders et le moteur. Gardez les modèles et les shaders à leur emplacement dans le projet.
2. Attendez que le rendu des sphères verte et en verre se stabilise. Faites glisser la souris avec le bouton gauche pour tourner, utilisez la molette pour zoomer et appuyez sur **Début** pour retrouver le cadrage initial.
3. Utilisez **Page haut** ou **Page bas** pour changer de scène. Essayez Ambre pour les reflets et Focus pour la profondeur de champ. Dans la visionneuse, **F12** ouvre ce manuel.

```powershell
.\scripts\build.ps1
.\RayXel-Studios.cmd
```

```image
{"id":"jade","src":"assets/jade.png","alt":"Studio Jade avec des sphères verte, cuivrée et en verre sur des socles blancs","controls":"minimal"}
```

## Pour aller plus loin {#next}

Pour déplacer la caméra, [choisissez un rendu interactif](doc:pipelines#choose). Pour comparer les plans, [réglez la mise au point](doc:focus#target). Pour conserver le résultat, [enregistrez l’image](doc:exports#viewer).
