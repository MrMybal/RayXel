# RayXel · Jalon 3

## Choisir un pipeline

Le [guide des modes et mods](mods/README.md) décrit les menus du sandbox et les fichiers `.rxmod`. Le sandbox démarre en temps réel avec ReSTIR DI/GI et CyNKP 2× si disponible. La CLI garde son mode progressif par défaut. Les presets sont partagés via [RenderMode](include/rayxel/render/RenderMode.h).

Le menu **Image → Résolution de rendu** permet de fixer la sortie de tous les modes jusqu'en 4K UHD et de conserver une fenêtre plus petite. Voir le [guide des résolutions](mods/README.md#choisir-la-résolution-de-rendu) pour les options de lancement et le réglage de l'inférence CyNDL.

## CyNDL Live

[RayXel-CyNDL.cmd](RayXel-CyNDL.cmd) ouvre le pipeline `cyndl`. Le moteur construit le G-buffer de la scène, trace un lot réduit de chemins de référence, puis exécute une ou deux mises à jour et une inférence CyNDL sur la même file Vulkan. Le menu CyNDL permet de choisir Lite, Balanced ou Ultra et de régler séparément les points et les samples par point. Le [comparateur des essais](RayXel-CyNDL.html) accepte les PNG enregistrés par le sandbox. Les commandes et limites figurent dans le [guide](mods/README.md#tester-cyndl-live). Le mode OnlineLive utilise la copie locale [vendor/cyndl](vendor/cyndl/README.md). Il démarre sans poids de démonstration ni fichier BakedConditioned.

En C++, utiliser `RenderMode::preset("cyndl")` et rattacher un NeuralHub à la session. L'API C expose `rxSessionRenderCyNdlStep` avec un diviseur de résolution de 1, 2 ou 4. `freezeNeuralWeights` interrompt l'apprentissage. Une étape produit une seule image. La statistique `accumulatedSamples` reste à 1.

## Rendu final et comparaison avec Cycles

Pour la scène Showcase, 128 échantillons par pixel donnent un aperçu propre. Le préréglage `--quality` utilise par défaut 512 échantillons par pixel et 12 rebonds à résolution native, sans ReSTIR ni reconstruction temporelle. Il applique Open Image Denoise à la fin du calcul HDR avant la transformation AgX.

```powershell
$bin = '.\build\win64-clang-release'
& "$bin\rayxel_cli.exe" --scene showcase --quality --width 512 --height 512 --spp 128 --no-hdr --no-ppm --png build/apercu.png
& "$bin\rayxel_cli.exe" --scene showcase --quality --width 512 --height 512 --no-hdr --no-ppm --png build/final.png --exr build/final.exr
```

Dans le sandbox, **H** bascule entre la prévisualisation et le calcul final de la vue courante. Une fois le calcul terminé, l'image reste affichée jusqu'au déplacement de la caméra ou à une réinitialisation. **S** pendant le calcul programme la sauvegarde à la fin. Les vues AOV et le tone mapping restent sélectionnables.

- Les lumières ponctuelles de rayon positif sont échantillonnées comme des sphères dans le tracé Wavefront, avec pondération MIS des trajets directs et réfléchis. Les murs des scènes intégrées respectent l'orientation de leurs normales. L'absorption dans le verre utilise la longueur du trajet intérieur et suppose des surfaces fermées sans milieux imbriqués.
- Le préréglage active une marche aléatoire isotrope pour les matériaux translucides opaques, sans couche de vernis ni duvet, sur un maillage fermé. Le trajet intérieur est limité à 96 étapes. Les autres cas conservent le modèle local. Cette approximation de diffusion homogène diffère du modèle de cire de Blender.
- `--clamp-indirect 10` est le réglage de qualité par défaut. Il réduit les points très lumineux issus de trajets indirects, au prix d'une perte possible d'énergie dans certaines caustiques. Les émissions visibles et les passes directes sont préservées. Utiliser `--clamp-indirect 0` pour désactiver cette limite. L'arrêt adaptatif reste désactivé sauf demande explicite.
- `--oidn` active le filtre seul, `--oidn-cpu` force le processeur et `--no-oidn` désactive le filtre du préréglage. Le filtre RT de qualité haute préfiltre albédo et normales à résolution native. Avec la super-résolution il utilise uniquement la couleur. La session réutilise le modèle et les allocations à résolution constante. Le premier passage inclut leur initialisation.
- En C++, appeler `RenderSettings::highQuality()`, effectuer les étapes de tracé puis appeler `RenderSession::denoiseOidn()` une fois. En C, `rxSessionDenoiseOidn(session, 0)` applique le filtre à la dernière image calculée. Les réglages C existants gardent leur disposition mémoire. Le filtre met à jour Combined et son affichage, sans affecter l'accumulation ou RawCombined. Le rendu suivant repart des échantillons bruts.
- Le SDK Windows x64 [Open Image Denoise 2.5.1](vendor/oidn/RAYXEL.md) est livré avec les licences. L'option CMake `RAYXEL_ENABLE_OIDN=OFF` permet de compiler sans ce SDK. Hors Windows, activer explicitement l'option et fournir le paquet CMake OpenImageDenoise.

### Comparaison reproductible

Depuis la racine du projet, après compilation, lancer Blender en arrière-plan avec [cycles_reference.py](scripts/cycles_reference.py), puis [compare_quality.py](scripts/compare_quality.py) avec Python, NumPy et Pillow. Le premier script crée une nouvelle scène en mémoire et vérifie le nombre d'échantillons écrit dans chaque PNG. Le second lance RayXel et génère le [comparateur autonome](build/quality-comparison.html) et les [mesures individuelles](build/quality-comparison.json).

```powershell
blender --background --factory-startup --python scripts/cycles_reference.py
python scripts/compare_quality.py --neural
```

**Tous les rendus** regroupe les sept presets, les sept mods fournis, les paires natives RayXel et Cycles et les variantes disponibles. Sélectionner une image pour ouvrir le comparateur A/B. Les deux sélecteurs sont indépendants pour un même cadrage. **Modules et mesures** donne les modules activés et chargés pour chaque configuration. CyNNL est la bibliothèque commune. ReSTIR DI/GI dispose de ses propres passes. ReSTIR PT peut évaluer les chemins avec ou sans les cinq modules de transport. CyNDL Live accepte les post-traitements Cy3DGNE et CyNFI.

[ReSTIR-PT-Neural](mods/ReSTIR-PT-Neural.rxmod) utilise les réservoirs ReSTIR avec le calcul des chemins par lots. Les lots partagent le même rayon caméra et les mêmes guides. Chaque chemin frais, temporel ou spatial est évalué sur la surface courante, avec ses propres requêtes neuronales. Les deux voisins lisent le réservoir temporel terminé. Un seul échantillon de sortie est publié par image. Seul le premier lot de chemins frais alimente l'apprentissage. Sans module de transport, le moteur revient au rejeu direct dans les shaders ReSTIR PT.

Sur un rapport existant, `python scripts/compare_quality.py --pt-neural-only` renouvelle les captures fixes et mobiles de ce mod. Les poids évoluent en ligne dans ces deux captures. Les conditions de charge GPU peuvent varier entre les séries.

Les boutons **PT avant / après** et **Neural-Lab avant / après** ouvrent les comparaisons des [variantes Fidèle](mods/README.md#comparer-les-variantes-fidèle). Pour recalculer les vues fixes et mobiles des variantes Fidèle et de ReSTIR PT Neural sur un jeu de captures existant, lancer `python scripts/compare_quality.py --variants-only`. Avec `--report-only`, le script reconstruit le rapport à partir des fichiers existants. Pour Neural-Lab Fidèle, le temps cumulé inclut le passage OIDN sur le HDR natif. La moyenne des étapes décrit uniquement le rendu avant OIDN. Les captures 720p des deux variantes suivent la même trajectoire de caméra dans une série séparée. Le passage OIDN est inactif pendant le mouvement. Utiliser `--variant-motion-only` pour renouveler uniquement les séquences mobiles de ces variantes.

La vue fixe mesure à 512 × 512 le cumul des étapes du rendu interactif. Les rendus finaux utilisent la médiane de trois essais après chauffe. La préparation des poids sur 32 étapes est chronométrée séparément pour Guided-128, Neural-Lab et les variantes neuronales à 128 spp. Le paramètre `--neural` renouvelle les deux essais supplémentaires du profil Qualité à cinq et huit modules. Sur cette scène, le verre et le métal changent sensiblement avec les huit modules activés.

La vue en mouvement utilise le sandbox en 1280 × 720, à 1 spp, avec 12 images de chauffe et 96 images chronométrées. Les PNG montrent la dernière image réelle et, avec CyNFI, l'image intermédiaire qui la précède. Le débit exclut les images interpolées. Les options `--modes-only` et `--motion-only` renouvellent respectivement les captures des modes et le seul passage mobile en conservant les références natives déjà disponibles. `--report-only` reconstruit le rapport hors ligne à partir des fichiers de mesure et des PNG sans appel au GPU.

Les archives facultatives `build/realtime-benchmark.txt`, `build/motion-reference.txt` et `build/motion-unreal.txt` contiennent les lignes `[Headless]` du tableau initial, de la première série complète et de la série mesurée pendant un bake GPU Unreal. La série avec bake est affichée séparément. Pour une mesure isolée, relancer le benchmark une fois le GPU disponible.

Sur la RTX 3090, en 512 × 512 avec OIDN GPU, 12 rebonds et seuil indirect de 10, les médianes de trois calculs après une image de chauffe à chaque réglage sont les suivantes. Le lancement et l'écriture des fichiers sont exclus. RayXel utilise Vulkan sans les couches de validation pour cette mesure et Blender 5.3.1 utilise Cycles avec OptiX et les données persistantes.

| Échantillons par pixel | RayXel | Cycles |
|---:|---:|---:|
| 64 | 0,532 s | 0,521 s |
| 128 | 0,722 s | 0,893 s |
| 512 | 3,123 s | 2,996 s |

Cette comparaison porte sur une seule scène. Les dimensions, la caméra et les lumières sont rapprochées dans les deux moteurs. Les matériaux OpenPBR et Principled, l'environnement, le décompte des rebonds et les transformations AgX ne sont pas strictement identiques. Les écarts de couleur mesurés dans les PNG incluent ces différences.

## Rendu et contrôles

Dans PowerShell depuis la racine du projet, compiler et lancer les tests GPU avec

```powershell
.\scripts\build.ps1 -Test
$bin = '.\build\win64-clang-release'
& "$bin\rayxel_sandbox.exe"
```

Le sandbox utilise le profil `InteractiveViewport`. La souris fait tourner la caméra et la molette règle la distance.

| Touche | Fonction |
|---|---|
| P | ReSTIR DI/GI. Un second appui revient au tracé progressif. |
| O | ReSTIR PT. Un second appui revient au tracé progressif. |
| J | Diffusion sous la surface par marche aléatoire sur Wavefront ou ReSTIR PT |
| Y | OIDN en fin de rendu ou à l’arrêt en aperçu Wavefront natif |
| K | Débruitage CyNKP à résolution native |
| U | Bascule CyNKP entre résolution native et super-résolution 2× |
| E | Rehaussement Cy3DGNE |
| L | Choix du modèle Cy3DGNE ou du traitement analytique quand E est actif |
| I | Interpolation CyNFI sur la vue Combined |
| 1 à 9 puis 0 | Combined, albédo, normale, profondeur, émission, mouvement, variance, diffuse, spéculaire, Cryptomatte |
| F1 à F4 | Diffuse directe, diffuse indirecte, spéculaire directe, spéculaire indirecte |
| F5 à F7 | Albédo diffus, albédo spéculaire, RawCombined |
| R, S | Réinitialiser les historiques, enregistrer PPM/HDR/EXR |

Une vérification Win32 dans une fenêtre masquée déplace la caméra et présente les images intermédiaires et réelles dans l'ordre. Pour six rendus, la sortie attendue est `real=6 intermediate=5`.

```powershell
& "$bin\rayxel_sandbox.exe" --present-test --width 384 --height 256 --frames 6
```

## Exemples CLI

Les deux commandes écrivent les fichiers sous `build`. Les options `--no-ppm` et `--no-hdr` désactivent les sorties historiques par défaut.

```powershell
& "$bin\rayxel_cli.exe" --scene showcase --width 512 --height 512 --spp 64 --bounces 8 --adaptive 0.05 --adaptive-min 16 --no-ppm --no-hdr --png build/jalon3-adaptive.png --exr build/jalon3-adaptive.exr
& "$bin\rayxel_cli.exe" --scene showcase --width 512 --height 512 --spp 24 --bounces 5 --restir-pt --upscale --3dgne-model --nfi --no-ppm --no-hdr --png build/jalon3-realtime.png --exr build/jalon3-realtime.exr
```

- En mode progressif, `--spp` fixe le maximum d'échantillons par pixel. Welford suit la luminance de chaque pixel et teste `sqrt(variance / n) / max(moyenne, 0.05)`. Le seuil zéro désactive l'arrêt anticipé. La couche `SampleCount.V` donne le nombre effectif.
- `--restir` active les réservoirs DI/GI. `--restir-pt` utilise le rejeu de chemins complets adapté de Cyveyl avec sélection temporelle puis spatiale. En temps réel, `--spp` indique le nombre d'images calculées à 1 échantillon par pixel. Le chemin PT utilise le rejeu des nombres aléatoires sans reconnexion hybride ni carte de duplication de Cyveyl Enhanced.
- `--nkp` conserve la résolution native. Avec `--upscale`, les chemins sont tracés à demi-résolution par axe, arrondie au supérieur. CyNKP utilise le modèle joint, un décalage Halton et les vecteurs de mouvement. Un rayon primaire supplémentaire par pixel de sortie fournit les guides de reconstruction. Les passes brutes exportées restent issues de la grille de tracé et sont répliquées à la taille de sortie.
- `--3dgne` utilise le traitement analytique et `--3dgne-model` charge le modèle local. `--nfi` calcule une image intermédiaire entre deux images réelles. La CLI exporte la dernière image réelle. La présentation des deux images est réservée au sandbox. Le débit visible dépend aussi de la synchronisation verticale.
- Les temps CLI mesurent les étapes de rendu, avec une mesure séparée pour la première étape. La compilation des pipelines et le chargement des modèles peuvent allonger le démarrage. Les applications conservent chacune leur cache Vulkan près de leur exécutable.

## Composition et API

L'EXR mono-partie contient 60 canaux flottants 32 bits sans compression. Les canaux racine R, G et B représentent Combined en HDR linéaire après les traitements activés, avant le tone mapping. Pour recomposer l'éclairage avant traitement, utiliser

```text
RawCombined = Emission + DiffuseDirect + DiffuseIndirect + SpecularDirect + SpecularIndirect
DiffuseDirect = DiffuseDirectDemod * max(DiffuseAlbedo, 0.02)
```

La même règle de remodulation s'applique aux autres lobes. Les passes spéculaires incluent la transmission. Les vecteurs de mouvement donnent `UV_précédentes - UV_actuelles`. La profondeur est en mètres. `CryptoObject00` contient deux couples identifiant et couverture. Les noms du manifeste sont `object_<objectId>`. Lorsque plus de deux objets couvrent un pixel, seuls les deux premiers identifiants distincts sont suivis.

En C, utiliser `rxSessionReadAovRgba32f` et `rxSessionSaveExr` dans [c_api.h](include/rayxel/c_api.h). Les valeurs 0 et 1 conservent leur sens dans les champs historiques. Les constantes `RX_RESTIR_PT`, `RX_NKP_UPSCALE_2X` et `RX_3DGNE_MODEL` sélectionnent les variantes supplémentaires. En C++, le profil `RealtimePreview` active DI/GI par défaut. Les autres profils utilisent les options explicites de [RenderSettings](include/rayxel/render/RenderSession.h).

## Vérification et périmètre

Le test [GPU et API C](tests/test_wavefront_gpu.cpp) relit les fichiers avec TinyEXR, teste la recomposition, le manifeste et les couvertures, l'arrêt et la reprise de l'échantillonnage, le débruitage, les changements de caméra et le mode 2× avec une taille impaire. Vérifier la mention `Validation=ON` dans le journal CTest pour confirmer le chargement de la couche Khronos.

### Résultats locaux sur RTX 3090

- La compilation Win64 Clang Release et CTest passent avec la validation Vulkan 1.4.341 active. Le test de présentation Win32 a présenté 6 images réelles et 5 intermédiaires, sans erreur ni avertissement.
- Sur la Cornell Box en 256 × 256, à 1 échantillon par pixel, le PSNR est de 19,67 dB en brut, 22,70 dB avec CyNKP natif et 26,49 dB avec OIDN CUDA. La référence utilise 64 échantillons par pixel. Le calcul borne les composantes linéaires à 2.
- Sur Showcase en 512 × 512 avec ReSTIR PT, 5 rebonds, super-résolution 2×, modèle Cy3DGNE et CyNFI, la CLI a mesuré 3,63 s pour la première étape avec le cache Vulkan existant et 12,79 ms en moyenne pour les 47 suivantes, hors présentation et export. À froid, la première étape a pris jusqu'à environ 33 s pendant les essais. Des fluctuations restent visibles sur les reflets.
- Blender 5.3.1 a reconnu les 22 passes des deux EXR. Le compositeur a relu Combined et DiffuseDirect à 512 × 512. La couverture moyenne de `object_1` extraite par le nœud Cryptomatte dans le rendu adaptatif vaut 0,07879754, identique à la lecture des deux couples de canaux. L'API générique `Image.size` a toutefois renvoyé 0 × 0 sur ces images multicouches. Utiliser le compositeur pour accéder aux passes. Houdini reste à vérifier.

Le plan d'architecture complet prévoit également des groupes de lumières, une passe de transmission distincte et un Shadow Catcher. Ces extensions restent à réaliser.
