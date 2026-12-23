# Préentraînement CyNDL Game Balanced pour RayXel

[Contrat de données](#contrat-cyndl-game-1) · [Message à l’agent RayXel](rayxel-game.fr.md) · [Entraînement](../tools/game.py) · [Convertisseur](../tools/game.cpp) · [Mesures de rendu](../tools/game_metrics.py)

**État du 19 décembre 2026.** Voir le [bilan des deux entraînements sur scènes réelles](pilote-rayxel.fr.md) et les commandes de reproduction. La chaîne synthétique est validée sur CPU, NVIDIA L4 dans le notebook existant `CyMotion` et Vulkan sur RTX 3090. L’identifiant colabconnect est `CyMotion`. La section *CyNDL · Game Balanced v5* commence à la cellule `b2dd69803e59` et finit à `864bae94c290`. Les sections réelles Sponza et Jungle commencent respectivement à `c07420301b8b` et `107e61329867`. Les 65 cellules antérieures ont été conservées. Aucune mesure T4.

## Résultats sur données synthétiques

Les 128 points couvrent diffus mat, métal, verre, ombre, forte luminance, modulation presque nulle, couche de vernis et fond émissif. Tirage avec remise de 4 096 points par étape. La MSE ci-dessous porte sur les sorties logarithmiques EMA des deux têtes en FP32, avec zéros pour les canaux masqués et division par 12 fois le nombre de points. C’est une erreur sur les données d’apprentissage. Elle ne mesure ni généralisation ni stabilité en mouvement.

| Machine et précision | MSE initiale | 32 étapes | 128 étapes | Temps cumulé | Points/s | Pic alloué |
|---|---:|---:|---:|---:|---:|---:|
| L4 FP32 avec reprise à 32 | 1,694382 | 0,116268 | 0,00058845 | 1,619 s | 323 779 | 100,98 Mio |
| L4 mixte avec reprise à 32 | 1,694382 | 0,116246 | 0,00058979 | 2,126 s | 246 623 | 100,98 Mio |
| L4 mixte sans interruption | 1,694382 | 0,116246 | 0,00058979 | 1,629 s | 321 943 | 100,98 Mio |
| CPU FP32 avec reprise à 32 | 1,694382 | 0,119041 | 0,00061189 | 3,318 s | 158 036 | sans objet |

PyTorch 2.14.1+cu130 sur L4, 2.13.0+cpu et NumPy 2.4.6 sur Windows. Le chronomètre inclut les lectures de blocs pendant les étapes et les synchronisations CUDA. Il exclut préparation, validation et sauvegardes. Le pic correspond à `max_memory_allocated` du processus. Ces exécutions courtes incluent les effets du démarrage. Aucun NaN ou débordement constaté. Le facteur de mise à l’échelle mixte est resté à 32. Le chargeur Vulkan de Colab a renvoyé −9 à `vkCreateInstance`. Les tests Vulkan utilisent la machine locale.

La parité initiale C++ / L4 donne un maximum absolu nul sur les 15 entrées, 2,38 × 10⁻⁷ sur les encodages, 1,49 × 10⁻⁷ sur les cibles, 1,19 × 10⁻⁷ sur les sorties des têtes, 1,91 × 10⁻⁶ sur les gradients et 2,38 × 10⁻⁷ sur les lobes HDR. Inverser la vue conserve le diffus direct et indirect à l’identique.

| Contrôle HDR | FP32, max / moyenne | Mixte, max / moyenne |
|---|---:|---:|
| C++ avant et après conversion des poids EMA en demi-précision | 0,005822 / 0,0001662 | 0,003485 / 0,0001122 |
| C++ rechargé et PyTorch L4, mêmes demi-poids | 9,54 × 10⁻⁶ / 2,25 × 10⁻⁷ | 1,05 × 10⁻⁵ / 2,27 × 10⁻⁷ |
| C++ rechargé et Vulkan 3090 après composition | 0,06152 / 0,002253 | 0,05177 / 0,002071 |

Les seuils s’appliquent canal par canal à `abs(test-ref)/(1+abs(ref))`. Cette normalisation évite la division par une valeur proche de zéro tout en bornant l’erreur relative des hautes lumières. Les calculs FP32 tolèrent 10⁻⁵ au départ et 2 × 10⁻⁵ après apprentissage pour les différences d’ordre des sommes et d’exponentiation. La conversion tolère 1 % pour l’arrondi de chaque couche en binaire16 et Vulkan 2 % pour l’arithmétique GPU supplémentaire. Les maxima normalisés mesurés sont respectivement 0,058 % et 0,352 % pour ces deux derniers contrôles.

Sur L4, un processus s’est arrêté à 32 et un autre a restauré `resume.pt`. À 128 étapes, les paramètres, EMA, moments, générateurs, historique et scaler mixtes sont identiques au témoin continu. Sur CPU les exports EMA sont identiques octet par octet. Un essai secondaire à 256 points a montré une MSE de 2,784 à 16 étapes. Le test de convergence doit couvrir suffisamment d’étapes. Les mesures de référence utilisent 4 096 points.

**Hybrid.** Le premier pas Adam avec réchauffement EMA remplaçait 9/11 de la moyenne préentraînée. `loadHybrid` utilise désormais la décroissance 0,985 dès le premier pas. Sur le même lot Vulkan, la RMSE HDR entre l’état initial et le premier pas passe de 2,595 à 0,01584 pour les poids FP32 et de 5,832 à 0,05722 pour les poids mixtes. Les deux têtes évoluent. En mode figé le résultat est inchangé entre deux rendus et `train` refuse la mise à jour. Le chargement Hybrid commence au même résultat que le figé. Le chemin d’inférence et les shaders sont inchangés.

## Reproduction locale

Depuis CyNDL dans un terminal développeur Visual Studio x64 avec Clang, Ninja, CMake et Slang dans le PATH. La compilation testée utilise Clang 19.1.5 et Slang 2026.23.1. Le voisin `../CyNNL` est en 0.4.1. Le contrôle de version dans `src/core.cpp` requiert 0.4.0, fournie par RayXel. Les sources Quality de CyNDL 0.3.0 et de la copie de RayXel correspondaient avant l’ajout de l’API Hybrid.

```powershell
$rx = '../../Rayxel'
$b = 'build/pretrain'
$r = 'build/repro-game'
cmake -S . -B $b -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_C_COMPILER=clang-cl -DCMAKE_CXX_COMPILER=clang-cl "-DCYNNL_DIR=$rx/vendor/cynnl" -DCYNNL_FETCH_SLANG=OFF
cmake --build $b --target cyndl-game cyndl-tests-quality cyndl-tests-cpu cyndl-tests-quality-vk cyndl-tests-vulkan -j 8
ctest --test-dir $b --output-on-failure
& "$b/cyndl-tests-quality-vk.exe" 3090
python -B tests/game_test.py "$b/cyndl-game.exe"
& "$b/cyndl-game.exe" fixture "$r/fixture"
python -B tools/game.py --fixture "$r/fixture" --out "$r/cpu" --steps 32
python -B tools/game.py --fixture "$r/fixture" --out "$r/cpu" --steps 128 --resume
& "$b/cyndl-game.exe" convert "$r/cpu/ema.bin" "$r/cpu/model.cyndl" "$r/fixture/train.bin"
python -B tools/game.py --fixture "$r/fixture" --out "$r/cpu" --verify "$r/cpu/model.cyndl"
& "$b/cyndl-tests-quality-vk.exe" 3090 "$r/cpu/model.cyndl" "$r/fixture/train.bin"
clang-cl /nologo /std:c++20 /EHsc /O2 "/I$rx/apps" "/I$rx/include" tools/rayxel_bounds.cpp "/Fo$b/bounds.obj" "/Fe$b/bounds.exe"
& "$b/bounds.exe" "$rx/scenes/intel/sponza.rxs"
```

`--shuffle` tire chaque lot dans toutes les vues d’apprentissage au lieu d’une vue par étape. `--bounds` remplace les bornes du manifeste par celles de la zone jouée, que le moteur doit reprendre du fichier avec `QualityModel::snapshotBounds`. Avec `-DCYNDL_TEST_DEVICE=3090`, CTest lance aussi le test Vulkan du profil Quality. Il lance le test Python quand l’interpréteur trouvé par CMake dispose de PyTorch, à choisir avec `-DPython3_EXECUTABLE`.

Utiliser un dossier de sortie neuf pour chaque expérience. `--steps` est le total visé. Pour un environnement CPU seul, configurer avec `-DCYNDL_ENABLE_VULKAN=OFF` et omettre les cibles et commandes Vulkan. [Le test Python](../tests/game_test.py) couvre la détermination des fichiers, la reprise, la corruption, le mauvais alignement du direct, les erreurs de partitions et la reprojection.

## Reproduction dans CyMotion

Utiliser exclusivement le MCP `colabconnect`. Vérifier nom, identifiant, rattachement L4 et disponibilité du noyau à chaque reprise. Lire les cellules et réutiliser la section CyNDL. Ne pas exécuter le notebook entier. Les sous-processus de calcul utilisent `python -I`. Le script refuse un GPU différent d’une L4 unique, vérifiée par PyTorch et nvidia-smi.

1. Exécuter CyNDL 1 et 2, puis le bloc `%%writefile` qui contient [game.py](../tools/game.py). Le répertoire isolé est `/content/cyndl_game_v5_01a28bf8`.
2. Avec `files.upload_file`, déposer uniquement les quatre fichiers synthétiques produits par `fixture` dans le sous-dossier `fixture`. Les cellules 3 et 4 entraînent en FP32, 5 et 6 en précision mixte, 7 sans arrêt et 8 vérifie les états. Pour rejouer dans la même VM, choisir des sorties libres ou restaurer un checkpoint au palier adapté.
3. Avec `files.download_file`, conserver dans le projet local les fichiers `report.json`, `ema.bin` et `resume.pt` de chaque variante. Le stockage de la VM est temporaire. Les exemplaires locaux de cette exécution sont dans `results/game/fp32` et `results/game/mixed`. Leurs empreintes ont été vérifiées. Convertir localement avec la commande ci-dessus en remplaçant le dossier CPU par celui de la variante.
4. Redéposer les deux paires synthétiques `model.cyndl` et `model.cyndl.pred` dans leurs dossiers fp32 et mixed, puis lancer CyNDL 9. Cette cellule vérifie le CRC, l’en-tête, les paramètres arrondis et les sorties C++ sur le GPU.

Pour un calcul plus long, enchaîner des paliers, télécharger `resume.pt` et le meilleur `best.bin` entre les paliers, puis reprendre avec `--resume`. Le checkpoint comprend paramètres maîtres FP32, EMA, AdamW, scaler, générateurs Python/NumPy/PyTorch CPU et CUDA, progression, chronométrage, configuration et empreintes des données. Reprendre sur la même version et le même GPU. La sélection des blocs et des points dépend uniquement des générateurs sauvegardés. Pour les deux scènes autorisées, seuls les points train et validation compressés et leurs métadonnées ont été envoyés. Les références de test restent locales.

## Contrat CyNDL-Game-1

Un dossier par scène et éclairage fixe. Un `manifest.json` UTF-8 et des blocs binaires sans en-tête, chacun relatif au dossier du manifeste. L’exemple décrit le début d’un export. Les positions des caméras sont illustratives. Les bornes et le soleil ont été mesurés dans `scenes/intel/sponza.rxs` en utilisant [le lecteur de géométrie RayXel](../tools/rayxel_bounds.cpp). Il y a 444 instances, un seul directionnel, un environnement noir et aucune instance émissive. Les six bornes incluent la marge de 0,01 m de `RxsScene.h`. Toujours reprendre les valeurs FP32 finales de `q.base.bounds` au moment de l’export.

```json
{
  "format":"CyNDL-Game-1",
  "scene":"sponza-colorful-curtains-sun-v1",
  "bounds":[-16.2555752,-1.14113498,-9.41208744,20.0113049,18.7672291,14.3739328],
  "position":"world", "motion":"prevUV-curUV", "primaryEmission":false,
  "sun":[0.0993807986,-0.993807971,0.0496903993,31,28.21,23.87],
  "sunRadius":0.0120000001,
  "views":[
    {"id":"a01","trajectory":"atrium-a","split":"train","size":[640,640],"spp":64,
     "camera":[-8.6,1.54,-0.32,1,0,0,0,1,0,60],"blocks":["a01/00.bin"]},
    {"id":"b01","trajectory":"balcon-b","split":"val","size":[640,640],"spp":128,
     "camera":[-5,1.7,0,1,0,0,0,1,0,60],"blocks":["b01/00.bin"]}
  ]
}
```

- `sun` contient la direction d’émission monde puis la couleur multipliée par l’intensité. Conserver aussi le rayon angulaire en radians. Pour Sponza, la couleur est (1, 0,910000026, 0,769999981), l’intensité vaut 31. `camera` contient l’œil monde en mètres, l’avant et le haut unitaires, puis le champ vertical en degrés. `size` vaut [largeur, hauteur]. Chaque vue et bloc a un identifiant unique. Une trajectoire appartient à un seul ensemble parmi `train`, `val`, `test`, `control`.
- Chaque bloc contient de 1 à 65 536 enregistrements de 192 octets, en petit-boutiste. Utiliser [writeGameBlock](../include/cyndl/game_points.hpp) sur les buffers lus après la réduction des chemins. Le lecteur [Dataset](../tools/game.py) valide manifeste et fichiers, lit un bloc à la fois et tire les blocs d’apprentissage proportionnellement à leur effectif. La validation parcourt tous les points de `val`. Les fichiers de test et de contrôle ne servent jamais à entraîner le réseau.
- Les exemples sont déjà associés par ligne. `surface` vaut `image[sample.pixel]` et `direct` vaut `directDiffuse[i]` pour la ligne i. Ne jamais indexer le direct par pixel. Préserver les identifiants en entiers même quand le motif binaire représente un NaN flottant.

| Octets | Contenu |
|---|---|
| 0–71 | 18 float32 de GBuffer, position xyz, profondeur linéaire, normale xyz, rugosité, vue vers l’œil xyz, métal, albédo RGB, émission primaire RGB |
| 72–107 | kd, f0 et kt RGB en float32 |
| 108–123 | IOR, transmission, coat, subsurface en float32 |
| 124–131 | material puis instance en uint32 |
| 132–139 | motionX, motionY en float32, UV précédent moins UV courant |
| 140–143 | pixel plein écran en uint32, y × largeur + x |
| 144–179 | diffus total, spéculaire et transmis, chacun en RGB HDR linéaire float32, hors émission primaire |
| 180–191 | diffus direct RGB float32 inclus dans le diffus total, aligné sur cet échantillon |

Dans `NeuralDeferred.slang`, la position est `ndlCameraWorld + s.posAndDepth.xyz`. Conserver cette somme. `PrimaryRay.slang` donne `prevUv - curUv`. La reprojection ajoute ce déplacement au centre courant. Les matériaux et le mouvement servent aussi aux contrôles. Le réseau ne reçoit que les entrées de `packQuality`. Pour plusieurs passes, conserver la surface primaire, les pixels et la caméra, changer les graines des chemins et pondérer toutes les moyennes par le nombre de chemins. La limite actuelle est 32 spp par passe et 16 384 points. Regrouper les moyennes **avant** l’encodage logarithmique.

## Modèle, poids et intégration

RayXel 0.1.0 utilise dans `mods/CyNDL-Jeu.rxmod` le profil 3, Balanced, 4 096 points, 1 spp, 2 pas, échelle 2, 6 rebonds, grille GI, échantillonnage mixte et temporel actifs, GTAO et SSGI désactivés. Le profil de base de `NdlSettings` est 0, il faut sélectionner le mod Jeu. `NeuralHub.cpp` crée `QualityModel` en `OnlineLive`, `separate=guided=stableDiffuse=logHDR=true`, graine 42, EMA active à 0,985, `contract=false`, vue directe. La graine de la deuxième tête est 43. `BakedConditioned` classique attend 19 entrées et ses poids sont incompatibles.

Le vecteur de 15 valeurs regroupe position normalisée saturée, vue, normale, rugosité et métal saturés, demi-IOR, transmission, coat et subsurface. Les deux grilles indépendantes sont trilinéaires, 10 niveaux de deux valeurs, résolutions ⌊8 × 1,5ˡ⌋, maximum 16 384 entrées par niveau. Chaque tête ajoute la normale SH2, OneBlob quartique à quatre cases et cinq scalaires. Seule la deuxième ajoute la vue SH3. Après remplissage par zéros à 48, chaque MLP possède trois couches ReLU de 64 neurones et une sortie Softplus de six valeurs. Les sorties sont direct et indirect diffus pour la première, spéculaire et transmission pour la seconde.

Les labels suivent `qLabels` et `qSeparateDiffuse`, avec division planchée à 0,001, résidu dans le spéculaire, Fresnel de Schlick, `log2(1+x)` et masque −1. L’apprentissage utilise `qGradient` divisé par 6 fois la taille du lot et AdamW, taux 0,006 pour le MLP et 0,008 pour la grille. L’EMA suit le réchauffement CyNNL pendant le préentraînement. L’AMP se limite aux MLP avec accumulation FP32. Les grilles, maîtres, gradients enregistrés, optimiseur et EMA restent FP32.

- `seed.bin`, `ema.bin` et `best.bin` utilisent le pont `CYGBv1` suivi de deux octets nuls, six bornes puis les paramètres FP32 de chaque tête, grille puis poids et biais par couche, matrices par lignes de sortie. `best.bin` correspond au meilleur score améliorant l’initialisation. Le convertisseur reçoit ces poids, le chemin de destination et le premier bloc train pour le contrôle. `--verify` compare le dernier `ema.bin` du dossier avec le v5. Pour contrôler le meilleur palier, placer une copie de `best.bin` sous `ema.bin` dans un nouveau dossier de vérification.
- `QualityModel::save` produit le fichier d’inférence v5 de 1 043 228 octets. L’en-tête de 56 octets contient magie, version, preset, mode, drapeaux, bornes, décroissance EMA, direction et graine. Les paramètres EMA binaires16 sont suivis du CRC32. `QualityModel::load` vérifie la configuration attendue, les valeurs et le CRC. Associer séparément la scène et la lumière au modèle, car le v5 ne les identifie pas. `.pred` contient les neuf sorties HDR rechargées par point, hors émission primaire.
- Pour démarrer dans une scène sans poids propres, appeler `loadDecoder` avec un fichier produit par `tools/decoder.py` et créer la session avec la configuration du mode en direct. Les MLP du fichier sont repris, les grilles repartent vierges sur les bornes demandées. Les mesures sont dans [le rapport du pilote](pilote-rayxel.fr.md).
- Pour charger en figé, appeler `load` et mettre `QualityFrame::points=0`. Pour Hybrid, appeler `loadHybrid` et créer la session avec **la configuration renvoyée par le modèle**, y compris `emaWarmup=false`, `mlpRate=0`, `gridRate=0,004` et `rawGradient=false`. La valeur `emaDecay` attendue est libre : elle ne sert qu’à l’apprentissage et n’empêche plus le chargement. Le MLP préentraîné reste fixe et seules les grilles apprennent en ligne, car le MLP est partagé par toutes les positions et son apprentissage sur une vue décalait la luminosité de la suivante. Les deux derniers arguments de `loadHybrid` permettent de choisir d’autres taux. Reprendre les bornes du fichier avec `QualityModel::snapshotBounds`. L’optimiseur redémarre avec des moments nuls. Prévoir une session séparée en cas de changement de configuration. Téléverser chaque tête avec `recordUpload`. Le moteur doit distinguer les modes et les fichiers dans la clé de cache. Le chargement v5 ne restaure jamais une progression PyTorch.

## Protocole des comparaisons RayXel

1. Choisir `sponza` Colorful Curtains, soleil fixe, sans LOD variable. Garder la première pose de référence de StudioScenes, œil (−8,6, 1,54, −0,32) et cible (−2,3, 2,58, −0,15). Définir huit parcours de huit vues pour l’apprentissage, deux autres de quatre vues pour la validation et une traversée indépendante d’au moins 120 images incluant couloirs, occultations des rideaux, surfaces réfléchissantes et retours de caméra. Séparer ces parcours avant toute sélection des pixels.
2. Commencer à 64 spp, passer à 128 selon l’écart entre deux graines indépendantes, mesurer le temps et le bruit par lobe. Réserver au moins trois contrôles à 256 spp ou plus. Les captures PT sont produites localement par RayXel. Pour les lots réels, reprendre la commande d’entraînement avec `--data DOSSIER --steps 1000 --interval 100`, une sortie propre et le même `--fixture` pour l’initialisation et le contrôle C++. Sur la L4 autorisée ajouter `--device cuda`. Ne prolonger que si la validation progresse. Garder le meilleur palier et tester une interruption à 500.
3. Comparer OnlineLive initialisé normalement, v5 figé et Hybrid sur la même machine de rendu, avec les mêmes trajectoires, lumière, graines, résolution, grille, échelle et réglages. Réinitialiser historiques et sondes entre variantes. Répéter avec et sans stabilisation, sans limitation FPS. Mesurer aux images 1, 30, 120 et garder les précédentes 29 et 119. Distinguer coût GPU de l’inférence, entraînement en ligne et durée de l’image complète. Les temps d’apprentissage Colab restent séparés.
4. [game_metrics.py](../tools/game_metrics.py) consomme un dossier par variante avec `0001.npz`, `0029.npz`, `0030.npz`, `0119.npz`, `0120.npz`. Chaque archive NumPy sans pickle contient `hdr` et `ref` RGB linéaires H×W×3 composés avec la même émission primaire, `world` et `normal` H×W×3, `depth` H×W, `ids` H×W×2 entiers matériau/instance, `motion` H×W×2, un identifiant texte scalaire `capture_id` commun à la pose, la lumière et la résolution, et les scalaires `infer_ms` et `frame_ms` mesurés par timestamps. Lancer `python -B tools/game_metrics.py online frozen hybrid online-off frozen-off hybrid-off`. Chaque ligne JSON donne PSNR et SSIM RGB avec affichage fixe √(x/(1+x)), SSIM gaussien 11×11 σ=1,5, MAE HDR et FPS de l’image complète. L’erreur temporelle est la MAE de la différence des résidus d’affichage face au PT après reprojection bilinéaire. Rejeter hors champ, fond, changement d’identifiants, produit des normales ≤ 0,9 ou distance monde supérieure au maximum de 1 cm et 1 % de la profondeur. Rapporter la couverture. L’image 1 n’a pas de prédécesseur.
5. Après validation sur Sponza, refaire la campagne sur Jungle Ruins, zone de la pyramide, avec de nouvelles bornes et un autre modèle. La scène Jungle fournie a aussi un ciel uniforme. Pour isoler le soleil, désactiver ce ciel explicitement et enregistrer le réglage. Garder les transferts entre scènes et les soleils mobiles pour une autre expérience.

