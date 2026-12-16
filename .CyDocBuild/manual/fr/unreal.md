---
id: unreal
title: Unreal Engine
description: Compiler le plugin de l’éditeur et conserver un aperçu de niveau en EXR multicouche.
section: RayXel
order: 5
sourceRevision: 1
---

## Préparer le plugin {#install}

Utilisez la version correspondant à votre installation d’Unreal Engine à partir de la 5.5. Après avoir [compilé RayXel](doc:overview#start), faites pointer `UE_ENGINE_ROOT` vers le dossier d’installation contenant le répertoire `Engine`. Pour la 5.5, exécutez ces commandes dans PowerShell.

```powershell
.\scripts\build-ue.ps1 -Version 5.5 -EngineRoot $env:UE_ENGINE_ROOT -Smoke
python scripts/package_plugins.py --unreal 5.5
```

Fermez le projet de destination. Décompressez l’archive correspondante de `dist` dans son dossier `Plugins`. Vérifiez le chemin `Plugins/RayXel/RayXel.uplugin` et conservez `Resources/Runtime` à côté de `Binaries` et `Source`. Activez RayXel dans **Edit → Plugins** et redémarrez l’éditeur si nécessaire. Pour un BuildId différent, recompilez avec le moteur du projet.

## Prévisualiser le niveau {#preview}

1. Ouvrez un niveau avec des maillages statiques visibles et une vue perspective. Choisissez **Window → RayXel**.
2. Sélectionnez la résolution et le pipeline, puis **Render / Sync level**. Déplacez la caméra du viewport. Pour reprendre les paramètres optiques d’une Cine Camera, pilotez-la et activez **Use piloted Cine Camera**.
3. Synchronisez à nouveau après une modification de la géométrie, des lumières, des matériaux ou du pipeline. **Pause** suspend les demandes. **Stop** libère la session GPU.
4. **Save multilayer EXR** écrit `Saved/RayXel/RayXel_<id>/RayXel.exr` dans le projet. Copiez le fichier avant de sauvegarder à nouveau dans la même session.

L’aperçu fonctionne dans l’éditeur. PIE, les jeux distribués et Movie Render Queue conservent leur moteur de rendu. Nanite utilise la géométrie classique disponible. Les personnages animés, Landscape, Niagara et les graphes de matériaux complexes sortent du périmètre de cet aperçu.
