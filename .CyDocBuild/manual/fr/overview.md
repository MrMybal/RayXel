---
id: overview
title: Premier rendu
description: Installer la visionneuse et cadrer une première scène de studio.
section: RayXel
order: 0
sourceRevision: 2
---

## Préparer Windows {#requirements}

Utilisez Windows x64, un pilote Vulkan 1.3 et une carte graphique compatible avec les requêtes de rayons. Téléchargez [l’installeur](https://github.com/MrMybal/RayXel/releases/download/v0.2.0/RayXel-0.2.0-win-x64-setup.exe) puis lancez **RayXel** depuis le menu Démarrer. Pour une copie portable, extrayez [tout le ZIP](https://github.com/MrMybal/RayXel/releases/download/v0.2.0/RayXel-0.2.0-win-x64-portable.zip) dans un dossier accessible en écriture et lancez `rayxel_sandbox.exe`.

## Ouvrir le studio Jade {#start}

1. La version installée et la copie portable démarrent sur Jade. Depuis les sources, les commandes ci-dessous compilent le moteur et ouvrent la même scène.
2. Attendez que le rendu des sphères verte et en verre se stabilise. Faites glisser la souris avec le bouton gauche pour tourner, utilisez la molette pour zoomer et appuyez sur **Début** pour retrouver le cadrage initial.
3. Utilisez **Page haut** ou **Page bas** pour changer de scène. Essayez Ambre pour les reflets et Focus pour la profondeur de champ. Dans la visionneuse, **F12** ouvre ce manuel.

Pour compiler les sources, installez les outils C++ x64 de Visual Studio et le SDK Windows. Ajoutez CMake 3.25+, Ninja, clang-cl, lld-link et slangc au PATH. Ouvrez PowerShell dans le dossier contenant `CMakePresets.json`.

```powershell
.\scripts\build.ps1
.\RayXel-Studios.cmd
```

```image
{"id":"jade","src":"assets/jade.png","alt":"Studio Jade avec des sphères verte, cuivrée et en verre sur des socles blancs","controls":"minimal"}
```

## Mettre à jour RayXel {#update}

Enregistrez votre travail puis choisissez **Aide → Rechercher des mises à jour**. CyInstaller consulte GitHub, présente les nouveautés et peut relancer la visionneuse après installation. Gardez le dossier `_cyinstall` à côté de l’exécutable. Si vous avez compilé les sources, installez d’abord la version publiée dans un autre dossier. Mettez à jour les plugins [Blender](doc:blender#install) et [Unreal](doc:unreal#install) séparément.

## Pour aller plus loin {#next}

Pour déplacer la caméra, [choisissez un rendu interactif](doc:pipelines#choose). Pour comparer les plans, [réglez la mise au point](doc:focus#target). Pour conserver le résultat, [enregistrez l’image](doc:exports#viewer).
