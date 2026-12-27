---
id: api
title: Intégrer RayXel
description: Créer une scène avec l’interface C et libérer ses ressources GPU.
section: RayXel
order: 6
sourceRevision: 2
---

## Créer une session {#create}

Incluez `include/rayxel/c_api.h` et liez la cible CMake `RayXel::Core` dans votre projet source. La compilation standard produit une bibliothèque statique. Regroupez les bibliothèques et les ressources du moteur. Vérifiez le `RxStatus` de chaque fonction qui en renvoie un.

1. Appelez `rxCreateContext` puis `rxCreateScene`. Pour une première image, utilisez `rxScenePopulateCornellBox`. Pour votre propre scène, appelez `rxContextSetSceneBounds` avec sa boîte en mètres avant les modes neuronaux : par défaut, ils ne couvrent qu’une pièce de 3 m.
2. Réglez la caméra avec `rxSceneSetCamera`. Pour la profondeur de champ, appelez ensuite `rxSceneSetDof`. Le rayon d’ouverture et la distance de mise au point sont exprimés en mètres.
3. Créez une session avec `rxCreateSession`. Gardez-la entre les étapes pour conserver l’accumulation progressive ou l’historique temporel.
4. Passez `RxRenderSettings` à `rxSessionRenderStep`. Pour CyNDL, utilisez `rxSessionRenderCyNdlStep` avec ses paramètres propres.

## Enregistrer et libérer {#release}

Après une étape réussie, appelez `rxSessionSaveExr` avec un chemin accessible en écriture. Pour un aperçu rapide, utilisez `rxSessionSavePpm`. En cas de succès comme d’erreur, libérez les ressources créées dans l’ordre inverse avec `rxDestroySession`, `rxDestroyScene` puis `rxDestroyContext`.
