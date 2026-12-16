# RayXel pour Blender et Unreal Engine

Les ZIP Windows x64 de `dist` contiennent le moteur Vulkan, les shaders, les modèles et les bibliothèques de débruitage. Le processus **rayxel_worker.exe** s'exécute localement avec sa propre session GPU. Blender et Unreal peuvent conserver leur API graphique habituelle. Les essais ont été effectués sur une RTX 3090.

## Blender

1. Dans **Édition → Préférences → Extensions**, ouvrir le menu en haut à droite puis **Installer depuis le disque**. Sélectionner `RayXel-Blender-Win64.zip` sans le décompresser. Activer RayXel.
2. Ouvrir `RayXel-Studio.blend` ou un fichier personnel. Dans les propriétés de rendu, sélectionner **RayXel** comme moteur.
3. Choisir le pipeline et les rebonds. **F12** calcule l'image de la caméra dans **Render Result**. Blender assure la gestion des couleurs et l'enregistrement. **Échap** interrompt le calcul.
4. Utiliser le mode **Rendu** de la vue 3D en perspective. **Aperçu (%)** réduit la résolution du viewport sans affecter F12. Chaque vue rendue utilise un processus et une copie de la scène sur le GPU.

L'extension lit les maillages évalués avec leurs modificateurs, les instances, les normales des coins, la carte UV active, les matériaux par face et les lumières. Elle couvre les valeurs simples du Principled BSDF, le verre, l'émission, une couleur de monde uniforme et les images reliées directement à Base Color. Une caméra perspective sans décentrement et des pixels carrés sont requis. Désactiver la région de rendu pour F12. L'aperçu interactif ne reproduit pas le décalage d'un cadre caméra zoomé ou déplacé dans l'interface.

## Unreal Engine

1. Fermer le projet de destination. Décompresser le ZIP correspondant à la version d'Unreal dans le dossier `Plugins` du projet. Vérifier le chemin `MonProjet/Plugins/RayXel/RayXel.uplugin`. Conserver **Resources/Runtime** à côté de **Binaries** et **Source**.
2. Ouvrir le projet. Si nécessaire, activer **RayXel** dans **Edit → Plugins** et redémarrer l'éditeur. Les binaires sont liés aux builds locaux. En cas de BuildId différent, recompiler le plugin à partir du code source fourni avec le moteur du projet.
3. Ouvrir le niveau, activer une vue perspective puis **Window → RayXel**. Ancrer l'onglet à côté du viewport pour garder les deux visibles.
4. Choisir la résolution et le pipeline, puis **Render / Sync level**. La caméra suit le viewport de niveau. Après une modification de la géométrie, des matériaux, de l'éclairage ou des réglages, cliquer de nouveau sur **Render / Sync level**. **Pause** suspend les nouvelles demandes. **Stop** libère la session GPU.
5. **Save multilayer EXR** écrit dans `Saved/RayXel/RayXel_<identifiant>/RayXel.exr`. Une nouvelle sauvegarde de la même session remplace ce fichier.

Ce module d'éditeur prévisualise le niveau. Il ne modifie ni le rendu du jeu en PIE, ni les builds distribués, ni Movie Render Queue. L'export parcourt les acteurs visibles et les maillages statiques chargés du niveau. Les instances ISM et HISM sont partagées. Pour Nanite, le plugin lit le maillage de rendu classique disponible. Les personnages animés, Landscape, Niagara, les volumes, les déformations du matériau et les graphes complexes ne sont pas interprétés.

Le transfert des matériaux couvre les constantes simples, des paramètres usuels comme `BaseColor`, `Base Color`, `Tint`, `Metallic`, `Roughness`, `EmissiveColor` et les textures de base BGRA8 accessibles via les données source. Une matière non reconnue utilise une valeur de repli. **Ambient light** contrôle le fond uniforme. Le ciel atmosphérique, le post-traitement et l'exposition automatique d'Unreal ne sont pas repris. Les unités photométriques restent approximatives.

## Profondeur de champ

La version 0.3.0 ajoute CyNDOF RT et PT aux trois choix existants. Fermer les anciennes sessions RayXel avant de mettre à jour le ZIP complet.

| Choix | Effet |
|---|---|
| Désactivée | Image nette, réglage par défaut. |
| Physical DOF | Chaque rayon primaire part d'un point du diaphragme circulaire et vise le plan de mise au point. Le flou se forme dans le rendu, y compris à travers les reflets. Essayer 128 samples en Wavefront avec OIDN. |
| Realtime DOF | Le GPU filtre les couleurs HDR après reconstruction ou débruitage, avant le tone mapping. Le rayon est limité à 24 pixels. La profondeur de la première surface peut laisser un liseré ou un reflet trop net sur le verre. |
| CyNDOF RT | Reconstruction du flou sur le HDR avec la profondeur et le mouvement. Compatible avec Wavefront, ReSTIR et CyNDL. |
| CyNDOF PT | Rayons de lentille en Wavefront natif, 1, 2 ou 4 spp par image. Le compteur indique des images reconstruites. OIDN est inactif. |

Les deux modèles CyNDOF 0.1.0 sont expérimentaux et sont livrés dans le ZIP. Pour tester PT, commencer à 2 spp en Full HD et cocher l'historique temporel. En QHD, choisir 1 ou 2 spp. En 4K, choisir 1 spp pour respecter la limite du tampon de lentille. Sélectionner PT bascule le moteur sur Wavefront. Passer ensuite sur ReSTIR ou CyNDL bascule le flou sur RT. Dans Unreal, relancer **Render** après un changement de moteur. Les zones nettes peuvent garder du bruit, surtout avec peu d'images.

Une petite valeur de f/ donne un flou plus marqué. Pour comparer à exposition constante, le réglage de l'ouverture modifie uniquement le flou. La mise au point est mesurée sur l'axe optique. Le profil de bokeh reste circulaire.

- **Blender** — Dans les propriétés de rendu de RayXel, choisir **Profondeur de champ** puis ajuster la focale, l'ouverture et l'objet cible ou la distance. Ces valeurs sont celles de la caméra active. Le sélecteur RayXel active l'effet indépendamment de la case de profondeur de champ native de Blender. En vue libre, RayXel utilise l'orientation de la vue et les réglages optiques de la caméra de scène.
- **Scène d'essai** — Ouvrir `RayXel-DOF.blend`, vérifier que le moteur RayXel est sélectionné et lancer **F12**. Le premier plan est net. Remplacer **01 - Terracotta** par **02 - Jade** dans le champ de mise au point. Ouvrir `RayXel-DOF.html` pour comparer les rendus déjà calculés.
- **Unreal** — Dans **Window → RayXel**, choisir le mode sous la résolution et démarrer **Render / Sync level**. La mise au point (cm), l'ouverture et la largeur du capteur (mm) peuvent ensuite être modifiées en direct. La focale est déduite du champ horizontal. Avec **Use piloted Cine Camera** et une Cine Camera pilotée, le panneau reprend sa focale, son ouverture et sa distance de mise au point courante si elle est disponible. Décocher cette option pour tester les valeurs manuelles.
- **Sandbox** — Ouvrir **Image → Profondeur de champ**. Le point peut suivre la cible de la caméra ou rester à une distance fixe. Essayer 2,75 m et f/0,35 dans la Cornell Box. **Tab** compare la passe brute à l'image traitée.
- **CLI** — Par exemple `rayxel_cli.exe --preset progressive --spp 128 --dof physical --focus 2.75 --f-stop 0.7 --oidn --png essai.png`. Les valeurs de `--dof` sont `off`, `physical` et `realtime`. Sandbox et CLI utilisent un capteur virtuel de 24 mm de haut.
- **API** — Configurer `CameraDesc::dofMode`, `apertureRadius` et `focusDistance` ou appeler `rxSceneSetDof` après `rxSceneSetCamera`. Les deux distances de l'API sont exprimées en mètres.

Le mode physique peut présenter du grain en mouvement à faible nombre de samples. Pour ReSTIR et CyNDL, laisser converger la caméra immobile. Le changement de mise au point relance la convergence. En mode temps réel, l'EXR applique le flou à Combined et préserve RawCombined et les guides. En mode physique, les rayons de la passe brute incluent déjà l'ouverture.

## Comparer les modes

| Pipeline | Premier essai conseillé | Compteur |
|---|---|---|
| Wavefront PT | 64 samples, 6 rebonds, OIDN | Samples par pixel. Débruitage à la fin. |
| ReSTIR DI / GI ou PT | 32 images, CyNKP 2× | Images successives à 1 spp avec réutilisation et reconstruction. |
| CyNDL Classic, Quality, Split ou Game | 128 images, 4 096 points, 1 sample par point, inférence 1/2 | Images d'apprentissage en ligne. Le budget de chemins par image vaut points × samples par point, hors sondes. |

Commencer en 960 × 540 ou 1280 × 720. La sortie peut atteindre la 4K UHD en fonction de la mémoire GPU disponible. Les textures de base sont réduites à 2 048 pixels maximum par axe. Le filtrage temporel de CyNDL et Cy3DGNE sont disponibles dans les deux intégrations. Les sondes du profil Jeu restent expérimentales et utilisent le volume de référence du moteur. Pour une grande scène, essayer aussi Split.

Le budget atteint, l'image reste affichée jusqu'au prochain mouvement. Les millisecondes correspondent à une étape du moteur, qui peut regrouper plusieurs samples Wavefront. Les FPS de l'onglet Unreal comptent les présentations du panneau et comprennent le rapatriement des pixels. Pour comparer le coût de deux pipelines, conserver le cadrage, la résolution et la charge GPU.

## Reconstruction des archives

Depuis la racine du dépôt sous PowerShell avec OIDN et CyNNL.

```powershell
.\scripts\build.ps1
python scripts/package_plugins.py --blender
.\scripts\build-ue.ps1 -Version 5.5 -Smoke
python scripts/package_plugins.py --unreal 5.5
```

Le script Unreal utilise un projet isolé dans `build/ue-5.5`. Adapter le numéro pour les autres versions. Le test démarre Unreal en mode NullRHI, lit une géométrie du moteur et vérifie que le rendu RayXel externe change avec la caméra et qu'un EXR est créé.

Le manifeste Blender indique GPL-3.0-or-later pour les scripts de l'extension. Le moteur RayXel reste un processus distinct. Les notices des composants tiers sont dans le sous-dossier `licenses` du moteur.
