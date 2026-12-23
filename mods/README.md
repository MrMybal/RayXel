# Modes, presets et mods RayXel

## Tester CyNDOF 0.1.0

Dans [RayXel Studios](../RayXel-Studios.cmd), choisir **Préréglages → CyNDOF-RT** pour ReSTIR PT avec CyNKP 2× ou **Préréglages → CyNDOF-PT** pour Wavefront natif à 2 spp. Les poids sont inclus dans le dossier `models` voisin de `shaders`. Ces modes expérimentaux gardent le cadrage de la scène.

Dans **Image → Profondeur de champ**, changer la mise au point entre les deux sujets. **CyNDOF / diagnostic → Avant / après** affiche la référence à gauche et la reconstruction à droite. **CyNDOF / optique** propose 1, 2 ou 4 spp en PT (maximum 2 en QHD, 1 en 4K), la rotation et les lamelles en RT. Le changement de mise au point réinitialise l'historique.

Sélectionner **CyNDOF PT** dans ce menu active Wavefront et retire l'upscaling, CyNKP, CyNFI, Cy3DGNE et OIDN. Pour conserver CyNDL ou ReSTIR, sélectionner **CyNDOF RT**. Un changement vers ces pipelines remplace PT par RT. Choisir un preset rétablit les réglages du preset.

## Tester en direct sous Windows

Double-cliquer sur [RayXel-Live.cmd](../RayXel-Live.cmd) depuis l'Explorateur. Le lanceur utilise la version Release compilée du sandbox avec la scène Showcase, ReSTIR PT et CyNKP 2× en 640 × 640. La barre de titre affiche le temps de rendu et les FPS. Le lanceur limite le calcul à 30 images par seconde. Le rendu utilise le GPU même si une autre application travaille dessus. Réduire la fenêtre ou appuyer sur **Espace** interrompt le calcul.

| Action | Commande |
|---|---|
| Tourner et zoomer | Faire glisser le bouton gauche, puis utiliser la molette |
| Comparer le brut à gauche et le résultat à droite | **Tab** active ou masque la séparation. Faire glisser le bouton droit la déplace |
| Voir toute l'image brute ou traitée | **F7** ou **1** |
| Tester CyNKP rapide et standard | **M** si CyNKP est actif |
| Activer CyNKP ou changer sa résolution | **K** pour le filtre, **U** pour la reconstruction 2× |
| Tester un autre pipeline ou un mod | Menus **Rendu**, **Préréglages**, **Modules neuronaux** et **Débruitage** |
| Tester le rendu final | **H** pour alterner avec le mode interactif, **Y** pour OIDN et **F8** pour OIDN rapide |
| Masquer ou afficher les compteurs | **F11** ou **Affichage → Temps de rendu et images/s dans le titre** |
| Activer ou retirer la limite de 30 images calculées par seconde | **F9** |

Les compteurs sont actualisés toutes les demi-secondes. Les **ms** mesurent la durée moyenne d'une étape de rendu, avec les traitements actifs. Les **FPS** comptent les images présentées à la fenêtre par seconde, avec les attentes de synchronisation et la limite F9. Avec CyNFI, la cadence des images calculées apparaît entre parenthèses. Par exemple, 60 FPS dont 30 rendus correspondent à 30 images calculées et 30 images interpolées par seconde.

Après une pause ou un changement de mode, la cadence réapparaît dès que la première mesure est disponible. Un rendu final terminé affiche le temps de calcul cumulé avec le débruitage éventuel et 0 FPS au repos. Dans la CLI, la cadence de calcul exclut l'affichage et la première image quand plusieurs images interactives sont demandées.
| Conserver les réglages | **Préréglages → Enregistrer les réglages actuels** |

La séparation est appliquée à l'affichage. Elle conserve les deux côtés de la même image calculée, sans modifier la sortie enregistrée. Avec la reconstruction 2×, le côté brut montre la grille tracée à demi-résolution par axe. Les images intermédiaires de CyNFI restent calculées mais ne sont pas présentées pendant la comparaison.

**CyNKP rapide** conserve la prédiction neuronale et l'historique temporel. Il saute les trois passes spatiales à trous sur le diffus et les trois sur le spéculaire. Plus de bruit peut subsister. **OIDN rapide** choisit le filtre Fast et utilise directement les guides disponibles sans les préfiltrer. Le changement de qualité d'OIDN relance le rendu final. Le gain dépend de la scène, de la résolution et du GPU.

Les options `--nkp-fast` et `--oidn-fast` existent dans les deux applications. Dans un mod, utiliser `modules=upscale,nkp-fast,steady` pour la reconstruction 2× rapide avec stabilisation, ou `modules=walk,oidn-fast` avec le preset `balanced` pour le rendu final. Les presets d'origine conservent leurs filtres habituels.

Le sandbox démarre sur **Temps réel** avec ReSTIR DI/GI et CyNKP 2× si CyNNL est disponible. Les changements de caméra conservent le pipeline choisi. Le menu **Rendu** sélectionne le calcul de la lumière. **Préréglages** charge une configuration complète, fournie ou lue dans le dossier `mods`, et enregistre la configuration courante. **Modules neuronaux** active les traitements compatibles.

| Preset | Pipeline | Réglages initiaux |
|---|---|---|
| `realtime` | ReSTIR DI/GI | Réservoirs directs et indirects, CyNKP 2×, stabilisation à l'arrêt |
| `realtime-pt` | ReSTIR PT | Rejeu de chemins de 4 rebonds, CyNKP 2×, stabilisation à l'arrêt |
| `progressive` | Wavefront PT | Accumulation native sans filtre |
| `neural` | Wavefront PT | CyNKP natif, 4 rebonds, limite indirecte de 10 |
| `balanced` | Wavefront PT | Rendu final à 128 spp, 12 rebonds, diffusion par marche aléatoire et OIDN |
| `quality` | Wavefront PT | Même configuration à 512 spp |
| `cyndl` | CyNDL Live | Éclairage neuronal, inférence à demi-résolution, apprentissage sur la scène avec 6 rebonds et marche aléatoire |

## Choisir la résolution de rendu

Dans **Rendu → Résolution de rendu**, choisir un carré de 640, 1 024, 1 536 ou 2 048 pixels de côté, ou un format 16:9 en HD (1 280 × 720), Full HD (1 920 × 1 080), QHD (2 560 × 1 440) ou 4K UHD (3 840 × 2 160). **Automatique** suit la taille de la fenêtre. Les lanceurs démarrent en 640 × 640.

La barre de titre indique la résolution de sortie. En taille fixe, agrandir la fenêtre change seulement la taille de l'aperçu. Les bandes éventuelles autour de l'image ne figurent pas dans les captures. La touche **Tab** et le glisser au clic droit permettent toujours de comparer le brut et le résultat traité.

Avec **Neural-Lab**, CyNPG et CyNVC traitent les rayons par lots de 1 048 576 au maximum, sans réduire la résolution. Pour une session interactive, commencer en HD ou en Full HD. En 4K, les huit modules peuvent saturer la mémoire vidéo, surtout si une autre application utilise le GPU. Si le premier rendu d’un mod renvoie une erreur récupérable, le viewer affiche la cause et revient au mode précédent.

Avec CyNDL, choisir **CyNDL → Résolution d'inférence → Native** pour calculer l'éclairage à pleine résolution. En **1/2**, une sortie 4K utilise une grille de base de 1 920 × 1 080. Pour comparer à poids constants, appuyer sur **F** avant de changer la résolution. Les profils Classic, Quality et Split conservent leur apprentissage. Pour une comparaison à cadrage identique, garder le même rapport largeur/hauteur. Le PNG enregistré via **CyNDL → Enregistrer cet essai en PNG** porte la résolution de sortie dans son nom.

Exemple avec une fenêtre de 960 × 540 et un rendu Full HD en inférence native.

```powershell
.\build\win64-clang-release\rayxel_sandbox.exe --live --preset cyndl --width 960 --height 540 --render-size 1920x1080 --ndl-scale 1
```

## Tester CyNDL Live

Lancer [RayXel-CyNDL.cmd](../RayXel-CyNDL.cmd) ou choisir **Préréglages → CyNDL Live**. Le menu **Rendu → CyNDL** conserve les réglages compatibles de la configuration courante. L'ancien preset `neural` reste disponible pour Wavefront avec CyNKP.

### Stabiliser le rendu CyNDL

Dans **CyNDL → Stabilité temporelle**, appuyer sur **Z** pour comparer avec et sans historique. Le titre indique **Temporel ON** ou **Temporel OFF**. La bascule efface l'historique du filtre et conserve les poids, le compteur d'apprentissage et la grille de sondes. Déplacer la caméra réutilise les surfaces visibles dans les deux vues.

- **Classique** stabilise la prédiction HDR. Les reflets nets gardent moins d'historique en mouvement.
- **Qualité** et **Deux réseaux** utilisent la reprojection native de CyNDL.
- **Jeu** ajoute à cette reprojection un filtre sur le diffus après le mélange de l'éclairage indirect et des sondes. Les reflets et la transmission gardent leur filtre natif. Ouvrir [RayXel-CyNDL-Jeu.cmd](../RayXel-CyNDL-Jeu.cmd) pour essayer ce profil.

**Tab** compare la sortie native de CyNDL aux traitements RayXel, dont la stabilisation supplémentaire en Classique et Jeu, puis Cy3DGNE si activé. La partie brute peut donc déjà contenir le filtrage interne de CyNDL. Pour désactiver la stabilisation des images, utiliser **Z**. **F** fige uniquement l'apprentissage et les sondes. CyNKP reste réservé aux autres pipelines.

Le réglage est activé par défaut. Les mods le conservent dans `ndl_temporal=1` ou `ndl_temporal=0`. La CLI et le sandbox acceptent `--ndl-temporal 1` et `--ndl-temporal 0`.

### Comparer deux essais

1. Dans le menu **CyNDL**, régler **Points d'apprentissage par image** sur 2 048 et **Échantillons par point** sur 1. Choisir **Repartir de zéro puis figer après → 256 images**. Garder la caméra fixe.
2. Lorsque le titre indique « Figé », choisir **CyNDL → Enregistrer cet essai en PNG**. Le fichier est enregistré dans `captures/CyNDL` depuis le lanceur. Chaque essai reçoit un nom distinct. La capture conserve la passe affichée, y compris en pause.
3. Passer à 4 ou 16 samples, puis recommencer avec la même durée et le même cadrage. Ouvrir le [comparateur CyNDL](../RayXel-CyNDL.html), cliquer sur **Ajouter mes PNG** et sélectionner les deux captures. **Superposer** fonctionne avec deux images de mêmes dimensions.
4. Essayer **8** pour le diffus, **9** pour le spéculaire et **1** pour l'image complète. Les touches **E** et **I** permettent d'ajouter Cy3DGNE et CyNFI. Les modules de transport ReSTIR, CyNKP et OIDN sont incompatibles avec ce pipeline. **Tab** compare les effets de post-traitement appliqués à la prédiction de CyNDL.

### Réglages du menu CyNDL

| Réglage | Valeurs dans le menu | Effet |
|---|---|---|
| Échantillons par point | **1**, 2, 4, 8, 16, 32 | Moyenne des chemins indépendants tracés sur chaque pixel choisi avant l'apprentissage. |
| Points d'apprentissage par image | **Auto** ou 256 à 16 384 | Nombre de pixels distincts tirés par image. Auto prend 1,5 % des pixels, arrondi au supérieur et limité à 16 384. |
| Rebonds maximum (menu **Rendu**) | 1 à 32, **6** par défaut | Profondeur des chemins de référence. |
| Mises à jour par image | 1 ou **2** | Nombre d'étapes d'optimisation sur le même lot de points. |
| Réseau | Léger, **Équilibré**, Ultra | Changer de réseau réinitialise ses poids et reprend l'apprentissage. |
| Résolution d'inférence | Native, **1/2**, 1/4 | Diviseur par axe. Le G-buffer et l'image finale conservent la résolution de sortie choisie. |

Le budget par image vaut **points × échantillons par point**. Par exemple, 2 048 points à 4 spp donnent 8 192 chemins de référence. Ils servent à entraîner le réseau qui prédit ensuite l'éclairage de l'image. Le budget peut atteindre 524 288 chemins à 32 spp sur 16 384 points. Les réglages élevés peuvent ralentir fortement l'affichage.

**F** fige ou reprend l'apprentissage. Une fois les poids figés, aucun chemin d'apprentissage n'est tracé. L'inférence reste active. **Apprendre une image de plus puis figer** avance d'une image. **X** remet uniquement CyNDL à zéro et relance l'apprentissage continu. Le titre compte les images d'apprentissage. Le menu indique aussi le total des mises à jour et les chemins tracés sur la dernière image.

Les changements de samples, de points, de rebonds, de mises à jour et de résolution conservent les poids. Pour comparer à partir du même état initial, utiliser **Repartir de zéro puis figer après** à chaque essai. Les choix vont de 8 à 1 024 images. Une comparaison à coût proche peut opposer 8 192 points à 1 spp et 2 048 points à 4 spp. Le nombre de chemins est le même, le nombre de points vus par le réseau diffère.

### Partir de poids déjà appris

Le profil **Jeu** avec le réseau équilibré démarre avec des poids appris au lieu d'une image noire. **CyNDL → Départ du profil Jeu** ou `ndl_start` choisit le point de départ.

| `ndl_start` | Départ |
|---|---|
| `trained` (défaut) | Poids de la scène s'ils existent (`models/cyndl/scene-sponza.cyndl` et `scene-jungle.cyndl`), sinon le décodeur |
| `decoder` | Décodeur appris sur d'autres scènes, grilles vides |
| `cold` | Rien d'appris |

**CyNDL → Correction du profil Jeu par des chemins tracés** ou `ndl_correction` corrige l'image là où les chemins tracés contredisent la prédiction. Les valeurs sont `off` (défaut), `points` (aux points d'apprentissage), `16` et `4` (un pixel sur 16 ou sur 4, avec 1 échantillon par point). `CyNDL-Jeu.rxmod` utilise `16`. Les options `--ndl-start` et `--ndl-correction` acceptent les mêmes valeurs. La grille de sondes ne couvre que le volume central de Showcase et Cornell. Ailleurs, le réseau est utilisé seul.

Les poids sont propres à la scène et restent en mémoire pendant la session. Les fichiers de mods conservent les réglages. La caméra utilise une projection sans profondeur de champ. Les reflets, la transmission et les zones récemment découvertes peuvent manquer de détails. Les AOV diffus et spéculaire contiennent la lumière totale. Les quatre passes directes et indirectes et la variance sont à zéro.

Les options `--ndl-spp` (1 à 32), `--ndl-points` (auto ou 1 à 16 384), `--ndl-steps` (1 ou 2), `--ndl-model` (lite, balanced ou ultra) et `--ndl-scale` (1, 2 ou 4) sont communes au sandbox et à la CLI. Les valeurs sont enregistrées par **Préréglages → Enregistrer les réglages actuels**.

En ligne de commande, `--frames` compte les images calculées. Pour le preset CyNDL, `--spp` reste un alias de `--frames`. Utiliser `--ndl-spp` pour changer le nombre de chemins par point. La première commande apprend pendant 256 images et exporte la dernière. La seconde fige les poids après 512 images d'apprentissage avant de calculer la sortie native.

```powershell
.\build\win64-clang-release\rayxel_cli.exe --scene showcase --preset cyndl --width 512 --height 512 --frames 256 --ndl-spp 4 --ndl-points 2048 --ndl-model balanced --ndl-steps 2 --png build/cyndl.png --no-hdr --no-ppm
.\build\win64-clang-release\rayxel_cli.exe --scene showcase --preset cyndl --width 512 --height 512 --ndl-scale 1 --warmup 512 --frames 1 --png build/cyndl-native.png --no-hdr --no-ppm
```

Le [comparateur local](../build/quality-comparison.html#cyndl) permet de choisir une autre référence ou de passer à la [caméra mobile](../build/quality-comparison.html#cyndl-motion). Pour renouveler ces deux captures dans un rapport existant, exécuter `python scripts/compare_quality.py --cyndl-only`.

## Activer les modules en ReSTIR PT

Pour les activer tous au démarrage, lancer [RayXel-PT-Neural.cmd](../RayXel-PT-Neural.cmd). Dans une fenêtre déjà ouverte avec la nouvelle version, choisir **Rendu → ReSTIR PT** puis **Modules neuronaux**, ou charger [ReSTIR-PT-Neural](ReSTIR-PT-Neural.rxmod) depuis **Préréglages** pour démarrer avec les cinq modules de transport. Les touches basculent les modules individuellement. Les cases cochées indiquent ce qui est demandé. L'effet dépend des surfaces éclairées et des lumières présentes.

| Touche | Calcul en ReSTIR PT |
|---|---|
| **N** | CyNRC estime la suite du chemin à partir du rebond choisi dans **Modules neuronaux → CyNRC / premier rebond lu dans le cache**. |
| **G** | CyNPG guide la direction du prochain rebond sur les surfaces compatibles. |
| **V** | CyNVC pondère le choix de la lumière quand il y en a plusieurs. |
| **C** | CyNCC estime les caustiques sur les surfaces diffusantes. |
| **B** | CyBSSRDF traite la diffusion sous la surface sur les matériaux qui la demandent. **J** choisit la marche aléatoire et désactive CyBSSRDF. |
| **F**, **X** | Figer ou reprendre l'apprentissage, réinitialiser les poids. |

**Rendu → Réglages ReSTIR PT** permet de choisir de 1 à 4 candidats et de basculer le MIS. Chaque candidat supplémentaire a un coût GPU. Le mod Neural commence à 1 candidat, avec 5 rebonds, MIS, CyNRC à partir du rebond 3 et CyNKP 2× stabilisé. L'apprentissage reste actif. Les réglages de transport restent en place lors du passage de Wavefront à ReSTIR PT. **Préréglages → Enregistrer les réglages actuels** conserve la combinaison choisie, sans enregistrer les poids appris.

CyNKP se règle dans **Débruitage**. Cy3DGNE et CyNFI restent dans **Modules neuronaux**. Avec CyNKP, CyNFI désactive la stabilisation à l'arrêt et réciproquement. La stabilisation temporelle CyNDL peut rester active avec CyNFI. Lancer le mod Neural pour expérimenter, puis essayer **ReSTIR-PT-Fidele** pour comparer les matériaux. La combinaison de tous les modèles ne garantit ni une réduction du bruit ni un gain de vitesse.

## Comparer les variantes Fidèle

Dans **Préréglages**, sélectionner un fichier pour l'appliquer à la caméra courante. **R** relance le rendu. Le même menu permet de retrouver le ReSTIR PT initial. Le mod **Neural-Lab** conserve les huit modules pour les essais.

- [ReSTIR-PT-Fidele](ReSTIR-PT-Fidele.rxmod) évalue quatre chemins par rayon primaire, avec six rebonds maximum. Le mélange des échantillons de la lumière et du matériau (MIS) rétablit notamment le reflet du plafonnier. La diffusion dans la cire est calculée par marche aléatoire. La reconstruction CyNKP 2× stabilise le résultat à l'arrêt. Pour réduire le travail GPU, essayer deux candidats.
- [Neural-Lab-Fidele](Neural-Lab-Fidele.rxmod) active CyNPG, CyNVC et CyNCC. CyNRC intervient à partir du quatrième rebond. La marche aléatoire remplace CyBSSRDF et Cy3DGNE est désactivé pour préserver les couleurs. L'aperçu garde CyNKP et CyNFI. À 128 spp sur une vue fixe, OIDN traite une fois le HDR brut avec les guides natifs. Le titre affiche **OIDN fixe**. Le calcul reprend au prochain déplacement.

Les captures 512 × 512 du comparateur utilisent une caméra fixe et, pour les deux variantes de Neural-Lab, 32 étapes de préparation puis des poids gelés. Dans le sandbox, les poids évoluent en direct. Le résultat peut varier légèrement. Les limites indirectes de 8 et 6 réduisent les contributions extrêmes et peuvent atténuer certaines caustiques.

## Utilisation

Le [comparateur RayXel et Cycles](../build/quality-comparison.html) montre les rendus et temps des six presets et des sept mods fournis. En vue fixe et en mouvement, les boutons **PT avant / après** et **Neural-Lab avant / après** comparent chaque variante avec son mode d'origine. Choisir **En mouvement** pour voir les captures sur la trajectoire du benchmark et les images intermédiaires produites par CyNFI. Dans **Modules et mesures**, chaque ligne ouvre la comparaison correspondante. Le [guide de reproduction](../JALON_3.md#comparaison-reproductible) décrit les mesures et la régénération du rapport.

Depuis la racine du projet, après compilation, lancer par exemple

```powershell
$bin = '.\build\win64-clang-release'
& "$bin\rayxel_sandbox.exe" --preset realtime-pt
& "$bin\rayxel_sandbox.exe" --mod mods/Live-Interpolation.rxmod
& "$bin\rayxel_sandbox.exe" --benchmark --preset realtime --width 1280 --height 720 --frames 96 --no-validation
& "$bin\rayxel_sandbox.exe" --benchmark --mod mods/Live-Interpolation.rxmod --frames 96 --png build/real.png --png-interpolated build/middle.png
& "$bin\rayxel_cli.exe" --mod mods/Guided-128.rxmod --warmup 32 --scene showcase --width 512 --height 512 --no-ppm --no-hdr --png build/guide.png
```

Le benchmark déplace la caméra sur Showcase et ignore les 12 premières images. Il mesure les étapes de calcul et la synchronisation avec le GPU. Les images intermédiaires sont comptées séparément. La présentation, la synchronisation verticale et les écritures sur disque sont exclues. Les options `--png` et `--png-interpolated` enregistrent les dernières sorties après la mesure. La seconde exige CyNFI et un historique valide.

### Mesure locale sur RTX 3090

Sur [96 images réelles](../build/realtime-benchmark.txt) avec caméra mobile et sortie 1280 × 720, sans validation Vulkan, les résultats à chaud sont les suivants. La première étape a pris 0,39 à 0,52 s avec le cache disponible. La compilation initiale des pipelines peut durer plusieurs secondes.

| Configuration | Grille tracée | Moyenne | 95e centile | Images calculées/s |
|---|---:|---:|---:|---:|
| ReSTIR DI/GI et CyNKP 2× | 640 × 360 | 7,84 ms | 8,78 ms | 127,6 |
| ReSTIR PT et CyNKP 2× | 640 × 360 | 11,37 ms | 12,23 ms | 88,0 |
| Wavefront et CyNKP natif | 1280 × 720 | 17,54 ms | 19,12 ms | 57,0 |
| Live-Interpolation | 640 × 360 | 10,41 ms | 10,98 ms | 96,0 |
| Live-Wavefront | 640 × 360 | 9,59 ms | 11,35 ms | 104,3 |

Les variantes 2× tracent aussi un rayon de guidage par pixel de sortie. Live-Interpolation a produit 96 images intermédiaires supplémentaires. Le débit réellement affiché dépend de la présentation et de l'écran. Pour examiner les différences sur une vue immobile en 512 × 512 après 48 images, comparer [DI/GI](../build/realtime.png), [ReSTIR PT](../build/realtime-pt.png) et [Wavefront 2×](../build/Live-Wavefront.png). Du bruit reste visible sur le plafond et les reflets. Le [rendu final à 128 spp](../build/balanced.png) utilise une accumulation native et OIDN.

Dans le sandbox, **P** ou **O** bascule entre Wavefront et la variante correspondante de ReSTIR. **H** passe au rendu final puis revient à la configuration précédente. **J** active la marche aléatoire, **Y** active OIDN dans les modes finaux ou à l’arrêt en aperçu Wavefront natif et **Z** stabilise les vues fixes. Les autres touches figurent dans les menus et dans le [guide du jalon 3](../JALON_3.md).

## Voir les matériaux neuronaux CyNM

La scène **Matériaux neuronaux** (`--scene materiaux`) montre quatre matériaux appris par [CyNM](../vendor/cynm), un vernis automobile, un velours, un métal brossé et un tissage. Leurs fichiers sont dans `models/cynm`. Seuls le path tracing Wavefront et les modes finaux évaluent ces réseaux. ReSTIR et CyNDL utilisent les paramètres OpenPBR de remplacement du matériau.

## Créer un mod

Utiliser **Préréglages → Enregistrer les réglages actuels** pour créer un nouveau `Custom-N.rxmod`. Il conserve le pipeline, les modules, le budget d'échantillons, le plafond de rebonds et la limite indirecte. La caméra, la vue AOV et les poids appris appartiennent à la session. Le dossier utilisé est `mods` dans le répertoire courant, avec repli sur le dossier du projet. Après édition d'un fichier, choisir **Préréglages → Actualiser la liste** et sélectionner le mod.

Un fichier texte UTF-8 peut également être écrit à la main. Le nom du fichier devient le nom du mod.

```ini
preset=realtime-pt
pipeline=restir-pt
bounces=5
samples=48
modules=upscale,steady
```

- Seul `preset` est obligatoire. Les autres champs remplacent les valeurs du preset. Les commentaires commencent par `#`.
- `pipeline` accepte `wavefront`, `restir-di-gi`, `restir-pt` ou `cyndl`. Avec `preset=cyndl`, les réglages sont `ndl_scale=2`, `ndl_spp=1`, `ndl_points=auto` (ou 0), `ndl_steps=2` et `ndl_model=balanced` par défaut. Les mods composent les passes disponibles dans le moteur. Ils ne chargent ni DLL ni code externe.
- `samples` fixe la cible des modes finaux. Pour la CLI, c'est un nombre d'images en temps réel ou un plafond d'échantillons en progressif. Les modes interactifs du sandbox continuent tant que la fenêtre reste ouverte, sauf si le module `oidn-idle` atteint sa cible. `bounces` va de 1 à 32 pour Wavefront et ReSTIR PT. DI/GI utilise son propre estimateur indirect.
- `modules` remplace la liste entière. Wavefront et ReSTIR PT acceptent `nrc,npg,nvc,ncc,bssrdf`. Le profil CLI `--neural` active ces cinq modules, tandis que le preset `--preset neural` privilégie CyNKP. `walk` et `bssrdf` sont deux méthodes exclusives pour les matériaux diffusants. `walk` et `clamp_indirect` sont utilisables avec Wavefront et ReSTIR PT.
- `pt_candidates` (1 à 4, par défaut 1) et `pt_mis` (0 ou 1, par défaut 0) règlent ReSTIR PT. Au-delà d'un candidat, la couleur est la moyenne pondérée des contributions évaluées. Un seul chemin est conservé pour le rejeu, et la masse de l'historique temporel est limitée à deux candidats.
- `nrc_bounce` (1 à 32, par défaut 1) règle le seuil à partir duquel CyNRC peut remplacer la suite du chemin.
- `oidn-idle` s'utilise en aperçu Wavefront natif sur la vue Combined. Il demande une compilation avec OIDN. **Y** le bascule et la reconstruction 2× le désactive. La CLI l'exécute en fin de calcul, sauf avec `--no-oidn`. Les tests en mouvement avec `--benchmark` conservent l'aperçu.
- Les trois pipelines peuvent utiliser `nkp`, `upscale` (CyNKP 2×), `3dgne`, `3dgne-model` et `nfi`. Les modes finaux restent en résolution native et peuvent utiliser `oidn`. Le module `steady` moyenne le HDR reconstruit quand la scène est immobile, avec une fenêtre plafonnée à 64 images. Il demande CyNKP avec ReSTIR ou la super-résolution. Il est exclusif avec `nfi`.
- Les fichiers incohérents sont refusés. Dans le menu, passer sur ReSTIR DI/GI désactive les modules de transport. Les options non disponibles sont grisées.

## Exemples fournis

- [Live-Wavefront](Live-Wavefront.rxmod) trace un chemin par pixel d'entrée et reconstruit en 2×.
- [Live-Interpolation](Live-Interpolation.rxmod) combine ReSTIR DI/GI, CyNKP 2× et CyNFI.
- [Guided-128](Guided-128.rxmod) utilise CyNPG et CyNVC en progressif avec OIDN.
- [Neural-Lab](Neural-Lab.rxmod) active les cinq modules de transport et les trois post-traitements neuronaux. Cy3DGNE y utilise son filtre analytique. Son réseau (`3dgne-model`, touche **L**) a été appris sur un autre moteur et colore en vert les zones sombres. Il doit être réentraîné sur des images RayXel avant d'être utile ici.
