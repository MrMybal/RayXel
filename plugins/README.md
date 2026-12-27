# RayXel pour Blender et Unreal Engine

Les [archives Windows x64](https://github.com/MrMybal/RayXel/releases/tag/v0.2.0) et les ZIP compilés dans `dist` contiennent le moteur Vulkan, les shaders, les modèles et les bibliothèques de débruitage. Le processus **rayxel_worker.exe** s'exécute localement avec sa propre session GPU. Blender et Unreal peuvent conserver leur API graphique habituelle. Les essais ont été effectués sur une RTX 3090.

## Blender

La version 0.4.0 exporte l’image du monde, sa puissance et sa rotation autour de Z. Fermez Blender avant de remplacer le ZIP complet. La mise à jour de la visionneuse ne remplace pas le moteur des plugins.

1. Dans **Édition → Préférences → Extensions**, ouvrir le menu en haut à droite puis **Installer depuis le disque**. Sélectionner `RayXel-Blender-Win64.zip` sans le décompresser. Activer RayXel.
2. Ouvrir `RayXel-Studio.blend` ou un fichier personnel. Dans les propriétés de rendu, sélectionner **RayXel** comme moteur.
3. Choisir le pipeline et les rebonds. **F12** calcule l'image de la caméra dans **Render Result**. Blender assure la gestion des couleurs et l'enregistrement. **Échap** interrompt le calcul.
4. Utiliser le mode **Rendu** de la vue 3D en perspective. **Aperçu (%)** réduit la résolution du viewport sans affecter F12. Chaque vue rendue utilise un processus et une copie de la scène sur le GPU.

L'extension lit les maillages évalués avec leurs modificateurs, les instances, les normales des coins, la carte UV active, les matériaux par face et les lumières. Elle couvre les valeurs simples du Principled BSDF, le verre, l'émission, une couleur de monde uniforme ou une HDRI équirectangulaire directement reliée à l’arrière-plan du monde et les images reliées directement à Base Color. Une caméra perspective sans décentrement et des pixels carrés sont requis. Désactiver la région de rendu pour F12. L'aperçu interactif ne reproduit pas le décalage d'un cadre caméra zoomé ou déplacé dans l'interface.

## Unreal Engine

Le [ZIP Unreal pour Windows x64](https://github.com/MrMybal/RayXel/releases/download/v0.2.0/RayXel-UE-Source-Win64.zip) contient les sources du module éditeur et le moteur Vulkan compilé avec ses ressources. Fermez l’éditeur, extrayez le dossier `RayXel` dans `Plugins` d’un projet C++ puis compilez la cible Editor avec votre version d’Unreal. Pour utiliser le laboratoire du dépôt, suivez les étapes ci-dessous.

1. Fermer le projet de destination. Copier `RayXel.uplugin`, `Binaries`, `Resources` et `Source` depuis `build/ue-5.5/Plugins/RayXel` dans le dossier `Plugins/RayXel` du projet. Adapter le numéro de version à l’installation d’Unreal. La version 0.6.4 utilise Niagara et nécessite le processus Vulkan et les shaders correspondants. Vérifier le chemin `MonProjet/Plugins/RayXel/RayXel.uplugin`. Conserver **Resources/Runtime** à côté de **Binaries** et **Source**.
2. Ouvrir le projet. Si nécessaire, activer **RayXel** dans **Edit → Plugins** et redémarrer l'éditeur. Les binaires sont liés aux builds locaux. En cas de BuildId différent, recompiler le plugin à partir du code source fourni avec le moteur du projet.
### Rendre dans la vue du niveau

1. Ouvrez un niveau contenant des maillages visibles ou un terrain. Dans une vue perspective, ouvrez le menu des modes de vue, généralement intitulé **Lit**, et activez **RayXel**. Un compteur apparaît en bas. Naviguez, sélectionnez les acteurs et utilisez les outils de transformation habituels.
2. Ouvrez **Window → RayXel**. **Wavefront PT** démarre à la résolution de la vue (jusqu’à 8,29 millions de pixels) avec 64 échantillons par pixel et six rebonds. **Open Image Denoise** intervient à la fin de l’accumulation. Pour naviguer plus vite, choisissez **ReSTIR PT**. Dans ce mode, décochez **CyNKP native** pour diviser par deux la largeur et la hauteur calculées.
3. Laissez **Sync actor edits automatically** coché pour suivre les déplacements, les ajouts et suppressions de maillages, les matériaux, les lumières, les poses et les particules. Décochez cette option pour figer la scène et laisser l’image converger. **Render / Sync level** force une nouvelle lecture complète. L’exposition et la mise au point réagissent en direct. Pour reprendre les paramètres optiques d’une Cine Camera, pilotez-la et activez **Use piloted Cine Camera**.
4. **Save multilayer EXR** écrit `Saved/RayXel/RayXel_<id>/RayXel.exr` dans le projet. Copiez le fichier avant de sauvegarder à nouveau dans la même session.
5. Fermer les réglages laisse le rendu actif. **Pause** fige l’image. Décochez **RayXel** dans le même menu ou cliquez sur **Stop** pour retrouver la vue Unreal. Pour une image 16:9 séparée, cochez **Separate preview only**, choisissez la résolution et cliquez sur **Render / Sync level**.

En mode viewport, RayXel désactive le rendu 3D de la vue perspective sélectionnée, y compris pendant **Pause**. Unreal gère encore les entrées, la détection des objets sous le curseur, le dessin de l’interface et la présentation des pixels. RayXel dessine des repères de transformation simplifiés. Le rendu Unreal reprend avec **Stop** ou un changement de mode. Les autres vues, PIE, les jeux distribués et Movie Render Queue restent indépendants. **Separate preview only** laisse le rendu Unreal actif.

Dans le dépôt source, une fois RayXelLab préparé pour UE 5.5, ouvrez `RayXel-Studio-UE.cmd` et cliquez sur **Render / Sync level**. RayXelLab recrée le studio temporaire à chaque lancement. Pour le compiler et l’ouvrir depuis PowerShell, exécutez `.\scripts\build-ue.ps1 -Version 5.5 -EngineRoot $env:UE_ENGINE_ROOT -StudioOpen`. Remplacez `-StudioOpen` par `-Studio -Panel` sur une machine compatible DXR pour comparer les rendus au Path Tracer d’Unreal. Les captures `StudioUnreal.png`, `StudioRayXel.png`, `RayXelOutdoorPT.png` et `RayXelViewport.png` se trouvent dans `build/ue-5.5/Saved`. Dans ce même dossier, ouvrez `Comparaison-PT.html` et déplacez la séparation pour comparer les rendus de chaque scène.

Ouvrez `RayXel-Cour-UE.cmd` pour visiter la cour des arcades et comparer la pierre procédurale, les reflets et la fontaine Niagara. Pour recréer les captures, remplacez `-StudioOpen` par `-Courtyard -Panel` et ouvrez `build/ue-5.5/Saved/Comparaison-Cour-PT.html`. Les deux scènes utilisent des ressources temporaires. RayXelLab active DXR pour sa référence Unreal.

### Vérifier l’export du niveau

Après **Render / Sync level**, le panneau indique les matériaux calculés (*baked*), les composants de terrain exportés (*terrain*), le type de ciel et les conversions simplifiées (*fallbacks*). La première synchronisation peut prendre du temps, notamment si Unreal compile des shaders. Relancez-la après avoir peint ou sculpté le terrain, réimporté une ressource, chargé des cellules, changé de pipeline ou modifié les options d’import. Une modification sans notification de l’éditeur peut aussi nécessiter une synchronisation manuelle.

Le plugin conserve le niveau dans le même processus Vulkan. Une transformation envoie une matrice par objet modifié. Une nouvelle pose remplace les positions et les normales des sections concernées. Les modifications d’éclairage renvoient les lumières et recalculent le ciel si nécessaire. Une modification visible relance l’accumulation. Les mises à jour de plus de 64 Mio passent par un fichier temporaire. Un redimensionnement de la vue, une modification du terrain ou la récupération de mémoire après de nombreux remplacements peuvent entraîner un rechargement complet.

- **Bake complex materials** évalue les graphes opaques, masqués et translucides, y compris la couleur, les normales, l’occlusion, la rugosité, le métal, l’opacité et les motifs émissifs. Pour les graphes statiques reconnus qui dépendent de la position dans le monde ou des sommets, RayXel calcule chaque section sur le maillage placé et écrit le résultat dans les UV de lightmap. Utilisez des UV sans chevauchement. **Bake size (px)** varie de 64 à 2048. Les grandes surfaces procédurales peuvent utiliser le double de la résolution dans la limite de 2048 pixels. Les effets liés à la caméra, au temps, à l’espace local, aux déplacements animés ou aux nœuds non reconnus peuvent différer.
- **Landscape** reprend la géométrie des composants chargés, leurs normales et les trous à la précision des cellules. Avec le calcul des matériaux actif, Unreal regroupe les couleurs des couches, la rugosité et le métal dans des textures par zone de terrain, jusqu’à 2048 pixels de côté. Pour les grands mondes, chargez les cellules utiles avant la synchronisation. Le quadrillage répétitif du sol par défaut utilise des niveaux de détail calculés en espace linéaire pour limiter le scintillement à distance.
- **Éclairage** — RayXel reprend le rayon d’atténuation, l’intensité indirecte et la projection des ombres. Les sources rectangulaires produisent une pénombre et apparaissent dans les reflets. Une surface translucide sans réfraction laisse passer une partie de la lumière directe. La teinte et l’intensité de la Sky Light pilotent l’éclairage indépendamment du ciel HDR visible.
- **Sky Atmosphere** capture six vues HDR du ciel depuis la caméra à la synchronisation et après une modification du ciel. Les maillages du niveau sont exclus. RayXel utilise cet environnement pour le fond, les reflets et l’éclairage. Il tient compte de l’absorption et de la diffusion atmosphériques sur la lumière du soleil. Un ciel analytique prend le relais si la capture échoue. La brume à distance reste approximative.
- **Use viewport exposure at start** reprend une fois l’exposition de la vue Unreal au démarrage. Ajustez **Exposure multiplier** si la lumière change. **Ambient light** ajoute une composante uniforme, à zéro par défaut. **Filmic display** applique une courbe filmique à l’affichage. Décochez cette option pour utiliser AgX. L’EXR conserve les valeurs linéaires de la scène.

- **Volumetric cloud sky** utilise un ciel HDR de 1024 × 512 pixels quand la capture des nuages Unreal réussit. Si le soleil atmosphérique projette les ombres des nuages, RayXel compare deux captures avec et sans nuages pour estimer leur épaisseur optique. Wavefront PT et ReSTIR PT évaluent l’atténuation le long des rayons du soleil. L’altitude et l’épaisseur de la couche donnent une parallaxe approximative. Relancez la synchronisation pour le vent ou les grands déplacements. La traversée d’un nuage et l’évaluation d’un graphe volumétrique arbitraire à chaque pas ne sont pas prises en charge. Un ciel analytique prend le relais si la capture échoue.
- **Animated skinned meshes** lit les poses que l’éditeur évalue déjà, jusqu’à 30 fois par seconde. RayXel déforme les sections du LOD 0 à partir des os et des poids accessibles au processeur. Les morph targets, le tissu et les déformations GPU restent exclus.
- **Niagara sprites and ribbons** lit la simulation jusqu’à 15 fois par seconde, avec un plafond de 16 384 sprites et segments de ruban par système. RayXel relie les points par identifiant et ordre, puis suit la largeur, la torsion et le dégradé HDR. Si le calcul des matériaux est actif, Unreal évalue l’émission ou la couleur de base et l’opacité du matériau sur un carré UV de 256 pixels de côté au maximum. RayXel applique en direct la couleur et l’alpha des particules. À défaut, il utilise un sprite à bord doux ou une bande simple. Les maillages Niagara, les paramètres dynamiques, les profils de ruban personnalisés et les effets liés à l’âge ou à la profondeur restent incomplets. La lecture des simulations GPU peut ralentir la vue ou ne fournir aucune donnée.
- Une section sans matériau reprend la surface par défaut du moteur. RayXel lit les paramètres scalaires et vectoriels des instances. Les entrées simples de **Specular** règlent la réflectance des diélectriques. En mode **Translucent** sans réfraction, les rayons traversent la surface en ligne droite et respectent le réglage simple ou double face. Les surfaces réfractives utilisent OpenPBR. Une opacité calculée sur UV 0 utilise le canal alpha de la couleur. Les effets à l’écran et le mélange additif restent approximatifs.

L’export accepte les maillages statiques, les instances ISM et HISM et la géométrie classique disponible pour Nanite.

## Profondeur de champ

Les deux plugins proposent CyNDOF RT et PT. Fermer les anciennes sessions RayXel avant de mettre à jour le ZIP complet.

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

Pour un aperçu séparé, commencer en 1280 × 720. La sortie peut atteindre la 4K UHD en fonction de la mémoire GPU disponible. Les textures de base sont réduites à 2 048 pixels maximum par axe. Le filtrage temporel de CyNDL et Cy3DGNE sont disponibles dans les deux intégrations. Les sondes du profil Jeu restent expérimentales et utilisent le volume de référence du moteur. Pour une grande scène, essayer aussi Split.

Le budget atteint, l'image reste affichée jusqu'au prochain mouvement. Les millisecondes correspondent à une étape du moteur, qui peut regrouper plusieurs samples Wavefront. Les FPS de l'onglet Unreal comptent les présentations du panneau et comprennent le rapatriement des pixels. Pour comparer le coût de deux pipelines, conserver le cadrage, la résolution et la charge GPU.

## Reconstruction des archives

Depuis la racine du dépôt sous PowerShell avec OIDN et CyNNL.

```powershell
.\scripts\build.ps1
python scripts/package_plugins.py --blender
.\scripts\build-ue.ps1 -Version 5.5 -Smoke
python scripts/package_plugins.py --unreal 5.5
```

Le script Unreal utilise un projet isolé dans `build/ue-5.5`. Adapter le numéro pour les autres versions. Le test démarre Unreal en mode NullRHI, lit une géométrie du moteur et vérifie que le rendu RayXel externe change avec la caméra et qu'un EXR est créé. Utiliser `-Panel` à la place de `-Smoke` pour tester le menu, l’affichage et les mises à jour successives dans une vue de niveau avec le GPU. Après compilation de `rayxel_worker`, exécuter `python tests/dcc_live.py` pour vérifier la transmission par pixel, les modifications en mémoire et la lecture d’une mise à jour sur disque sous Windows.

Le manifeste Blender indique GPL-3.0-or-later pour les scripts de l'extension. Le moteur RayXel reste un processus distinct. Les notices des composants tiers sont dans le sous-dossier `licenses` du moteur.
