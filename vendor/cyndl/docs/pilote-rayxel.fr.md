# CyNDL Game Balanced sur Sponza et Jungle Ruins

Le 19 décembre 2026, deux modèles distincts ont été entraînés sur la NVIDIA L4 du notebook **CyMotion**. Le pilote local RayXel sur RTX 3090 a chargé et rendu les deux fichiers Quality v5 en modes figé et Hybrid. Pour ces deux éclairages fixes, je recommande le modèle figé. Il conserve le gain dès la première image et évite les mises à jour en ligne. L’intégration permanente relève de l’[agent RayXel](rayxel-game.fr.md). Son dépôt est resté en lecture seule.

Les chemins du tableau sont relatifs au dossier de ce guide. Les poids, les points de reprise et les mesures sont des fichiers locaux produits par les essais. Ils ne sont pas distribués avec les sources.

| Scène | Poids v5 | Checkpoint de reprise | Comparateur autonome |
|---|---|---|---|
| Sponza Colorful Curtains | Étape 4 000 (`../results/game/sponza/selected-v1/model.cyndl`) | Étape 4 000 (`../results/game/sponza/step4000/resume.pt`) | Sponza (`../results/game/sponza/Sponza.html`) |
| Jungle Ruins, pyramide | Étape 3 700 (`../results/game/jungle/selected-v1/model.cyndl`) | Étape 4 000 (`../results/game/jungle/step4000/resume.pt`) | Jungle (`../results/game/jungle/Jungle.html`) |

Ce tableau et les sections plus bas décrivent la première livraison, conservée dans `selected-v1`. Les dossiers `selected` contiennent désormais les poids de la révision ci-dessous.

## Révision : changements de vue, mélange global et bornes de zone

Mesures du pilote sur RTX 3090, 640 × 640, profil Jeu, PSNR d’affichage face à une référence de 256 chemins par pixel. Un changement de vue reste 120 images sur une vue, se déplace en 30 images puis reste 120 images sur la suivante.

**Hybrid.** Le MLP est partagé par toutes les positions. Son apprentissage en ligne sur une vue décalait la luminosité de la suivante. `loadHybrid` le fige et les grilles apprennent à 0,004 au lieu de 0,008. Le tableau utilise les poids de la première livraison.

| Arrivée sur la nouvelle vue, 1re image | Figé | Hybrid avant | Hybrid après |
|---|---:|---:|---:|
| Sponza, sombre vers claire | 30,46 | 22,85 | 30,48 |
| Sponza, claire vers sombre | 30,78 | 28,86 | 30,58 |
| Sponza, deux vues de validation | 31,32 | 29,66 | 31,40 |
| Jungle, sombre vers claire | 22,69 | 21,96 | 22,52 |
| Jungle, claire vers sombre | 27,56 | 27,22 | 27,42 |

Avec ces éclairages fixes, Hybrid reste au niveau du figé, à ±0,3 dB selon la vue. Son intérêt est un éclairage qui s’écarte du préentraînement, ce que ces deux scènes ne mesurent pas.

**Mode en ligne sans poids préentraînés.** Sur une vue sombre la sortie restait noire : la Softplus de sortie saturait après un dépassement d’Adam et ne recevait plus de gradient. `QualityConfig::rawGradient` divise le gradient par la pente de la Softplus. Sur Sponza, la vue sombre passe de 17,72 à 30,17 dB après 120 images et l’arrivée sur la vue claire de 5,64 à 13,65 dB. Avec `emaDecay` à 0,95 au lieu de 0,985 dans le moteur, cette arrivée monte à 17,07 dB pour 12 à 35 % de scintillement en plus, stabilisation active.

**Poids.** `game.py --shuffle` tire chaque lot dans toutes les vues d’apprentissage. Pour Jungle, `--bounds` remplace les bornes de la scène, 8 005 × 167 × 3 048 m, par celles de la zone parcourue, 121 × 18 × 93 m : les cellules les plus fines passent de 26 m à 0,4 m de large. Entraînement local CPU FP32, 4 000 étapes, meilleur palier sur la validation.

| Scène | Entraînement | MSE validation | Parcours de test, figé | Quatre ou deux vues de référence, figé |
|---|---|---:|---:|---:|
| Sponza | Première livraison | 0,007078 | 27,07 | 29,28 |
| Sponza | Mélange global | 0,006173 | 27,39 | 29,54 |
| Jungle | Première livraison | 0,010067 | 25,54 | 25,05 |
| Jungle | Mélange global, bornes de zone | 0,006059 | 26,63 | 26,41 |

Le moteur doit créer la configuration avec les bornes du fichier, lues par `QualityModel::snapshotBounds`. Avec les bornes de la scène, `load` refuse le fichier de Jungle. Hors de la zone, les positions sont ramenées à son bord. En mode en ligne aussi, passer les bornes de la zone jouée plutôt que celles de la scène donne sur Jungle 27,29 dB au lieu de 25,94 à la dernière image du parcours.

### Coût GPU par passe

`VkQualitySession::setProfiling(true)` entoure les passes de `recordLighting` d’horodatages GPU, et `timings()` rend ceux de l’image précédente. Dans le pilote, la variable `CYNDL_TIMINGS` nomme un fichier CSV qui reçoit une ligne par image. Médianes sur le parcours de test de Sponza, images 21 à 120, RTX 3090, profil Jeu, en millisecondes. Le total Hybrid comprend 0,02 ms de préparation et de résidu.

| Image | Mode | Version | Pack | Inférence | Resolve | Filter | Entraînement | CyNDL | Image GPU |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 640 × 640 | Figé | Avant | 0,47 | 0,42 | 0,56 | 0,41 | | 1,86 | 3,12 |
| 640 × 640 | Figé | Après | 0,16 | 0,41 | 0,41 | 0,13 | | 1,11 | 2,14 |
| 640 × 640 | Hybrid | Avant | 0,48 | 0,42 | 0,56 | 0,39 | 1,18 | 3,04 | 5,31 |
| 640 × 640 | Hybrid | Après | 0,16 | 0,42 | 0,41 | 0,13 | 1,17 | 2,30 | 4,33 |
| 1 920 × 1 080 | Figé | Avant | 2,75 | 1,79 | 3,12 | 2,74 | | 10,40 | 16,36 |
| 1 920 × 1 080 | Figé | Après | 0,77 | 1,80 | 2,02 | 0,83 | | 5,41 | 11,04 |
| 1 920 × 1 080 | Hybrid | Avant | 2,54 | 1,79 | 2,94 | 2,68 | 1,19 | 11,15 | 17,96 |
| 1 920 × 1 080 | Hybrid | Après | 0,77 | 1,77 | 2,03 | 0,82 | 1,16 | 6,58 | 13,08 |

Le tableau « Coût du rendu » plus bas date d’avant ce changement. Les trois passes autour du réseau coûtaient plus que le réseau. La cause est dans le code généré : Slang ne garde pas en registres une structure lue dans un tampon, et chaque fonction qui reçoit la `QualitySurface` du pixel relit ses champs. `loadSurface` et `loadPast` copient désormais les champs une fois, et les lectures voisines ne prennent que les champs comparés. `QualityResolve` écrit aussi le pixel reconstruit non filtré, ce qui laisse `QualityFilter` ne traiter que les pixels dont la variance demande un filtrage, entre 33 et 47 % de l’image sur ce parcours.

Les images figées diffèrent de l’ancienne version d’au plus 5 × 10⁻⁶ en HDR, sur moins de 3 % des valeurs. Un parcours par tuiles de 16 × 8 et la réutilisation du voisin le plus proche dans la reprojection n’ont rien apporté et ne sont pas retenus. L’inférence et l’entraînement restent ceux de CyNNL.

### Zone couverte par les vues

Les 72 vues de Sponza placent toutes la caméra dans la nef, à moins de 2 m de son axe. Dans les arcades latérales, jamais vues de l’intérieur, les poids donnent des taches sombres et claires sur les voûtes et les murs : les tables de hachage y renvoient des valeurs apprises ailleurs. Hybrid part de ces valeurs et ne les corrige que lentement.

`python -B tools/sponza_pilot.py plan <dossier> --wide` ajoute vingt trajectoires : les deux arcades, les déambulatoires, les galeries de l’étage et la nef vue de haut, soit 200 vues d’apprentissage et 20 de validation. Le plan par défaut est inchangé. Entraînement local de 16 000 étapes avec `--shuffle`, meilleur score de validation à 12 000. PSNR en figé face à une référence 256 spp, après 120 images à l’arrêt pour Hybrid.

| Vue | Poids | Figé | Hybrid |
|---|---|---:|---:|
| Arcade z = +4,6, dans l’axe | 72 vues | 26,25 | 30,00 |
| Arcade z = +4,6, dans l’axe | 220 vues | 31,25 | 31,43 |
| Arcade z = +4,6, vers la voûte | 72 vues | 25,68 | 30,45 |
| Arcade z = +4,6, vers la voûte | 220 vues | 31,00 | 31,12 |
| Arcade z = −4,6, vers la voûte | 72 vues | 26,90 | 30,59 |
| Arcade z = −4,6, vers la voûte | 220 vues | 31,41 | 31,45 |
| Parcours de test dans la nef | 72 vues | 27,39 | 27,37 |
| Parcours de test dans la nef | 220 vues | 27,66 | 27,66 |

Ces trois vues d’arcade partagent leur position avec des trajectoires d’apprentissage, la première aussi sa direction. Les poids de 72 vues restent dans `selected-v2`, le jeu élargi dans `results/game/sponza-wide`. Un modèle ne vaut que là où ses vues sont passées : la même règle s’applique à Jungle hors de la zone de la pyramide.

### Couverture automatique

`tools/coverage.py` remplace les trajectoires écrites à la main. À partir d’une position de départ, il capture des sondes de 32 × 32 dans six directions, place de nouvelles caméras dans l’espace libre entre chaque caméra et les surfaces qu’elle voit, à distance fixe les unes des autres, puis recommence jusqu’à ce que plus rien ne soit atteignable. Chaque position est ensuite capturée dans six directions à 128 spp. Une position sur dix est réservée à la validation.

```powershell
python -B tools/coverage.py $rx results/game/sponza-auto --seed -8.6 1.54 -0.32
python -B tools/game.py --fixture results/game/fixture --data results/game/sponza-auto --out build/retrain/sponza-auto --steps 16000 --interval 800 --shuffle
```

`--spacing` règle la distance entre caméras (3 m par défaut), `--clearance` la distance aux surfaces, `--box` limite la zone, `--seed` se répète pour des zones non reliées. Les rayons vers le ciel ne créent pas de caméra. Le pilote ne charge que Sponza et Jungle (`--jungle`).

Sur Sponza, un seul départ dans la nef donne 140 positions en sept tours et 34 secondes : rez-de-chaussée, arcades, galeries et hauteurs de l’atrium. Aucune des vues de mesure ci-dessous n’appartient à ce jeu.

| Poids | Arcades, figé | Arcades, Hybrid | Nef, parcours figé | Nef, parcours Hybrid |
|---|---:|---:|---:|---:|
| 72 vues dans la nef | 26,28 | 30,35 | 27,39 | 27,37 |
| 220 vues manuelles | 31,22 | 31,33 | 27,66 | 27,66 |
| 140 positions automatiques | 30,14 | 30,87 | 26,90 | 27,02 |

Les arcades sont la moyenne des trois vues du tableau précédent. Le jeu automatique retire les taches sans connaître la scène, et perd 0,8 dB dans la nef face au jeu manuel : ses caméras se répartissent dans tout le volume, dont plus d’un tiers au-dessus de 10 m, alors que le jeu manuel concentre les siennes à hauteur de joueur. Resserrer les caméras à 2 m, soit 912 positions, n’apporte rien : 27,04 dB dans la nef et 29,75 dans les arcades en figé. La limite est la capacité du modèle répartie sur tout le volume, pas la quantité de vues.

## Vers un modèle général, sans entraînement par scène

Le modèle Quality v5 mémorise une scène dans ses grilles. Deux pistes ont été mesurées pour s’en passer : un MLP partagé entre scènes dont les grilles s’apprennent en direct, et un débruiteur qui ne mémorise rien. RTX 3090, profil Jeu, 640 × 640, références à 256 spp. Chaque vue part d’un processus neuf. Les colonnes donnent le PSNR aux images 1, 5, 15, 30, 60 et 120.

### Décodeur partagé, grilles apprises en direct

`tools/decoder.py` entraîne les deux MLP par épisodes. Chaque épisode repart de grilles vierges et apprend une vue, comme le moteur en direct, pendant 120 étapes. Les MLP persistent d’un épisode et d’une scène à l’autre : ils apprennent à répondre sur des grilles vides et à lire des grilles de tout âge. `QualityModel::loadDecoder` charge ces MLP dans n’importe quelle scène, avec des grilles vierges sur les bornes demandées et les réglages d’un départ à froid. Le format de fichier et le coût par image sont ceux du mode en direct.

```powershell
python -B tools/decoder.py --fixture results/game/fixture --scene results/game/sponza-wide results/game/sponza-auto --out build/decoder
build/pretrain/cyndl-game.exe convert build/decoder/decoder.bin build/decoder/model.cyndl results/game/sponza/train0_0.bin
build/pilot/pilot.exe $rx plan.txt sortie decoder 1 build/decoder/model.cyndl --jungle
```

Chaque décodeur est testé sur la scène qu’il n’a jamais vue : 24 000 étapes, 4 épisodes en parallèle de 1 024 points, 31 ms par étape sur 8 threads, soit 12 minutes. Sur Jungle, tous les modes en direct reçoivent les bornes de la zone jouée par `CYNDL_BOUNDS`. Sponza est la moyenne de quatre vues, deux dans la nef et deux dans les arcades, Jungle de deux vues près de la pyramide.

| Scène testée | Départ | 1 | 5 | 15 | 30 | 60 | 120 |
|---|---|---:|---:|---:|---:|---:|---:|
| Sponza | En direct, poids aléatoires | 9,01 | 14,72 | 20,26 | 25,01 | 27,62 | 28,75 |
| Sponza | MLP des poids Jungle, tel quel | 16,62 | 19,31 | 23,98 | 27,14 | 28,51 | 29,09 |
| Sponza | Décodeur entraîné sur Jungle | 20,82 | 22,82 | 26,16 | 27,74 | 28,56 | 29,09 |
| Sponza | Décodeur entraîné sur les deux | 22,75 | 25,28 | 26,66 | 27,55 | 28,38 | 28,92 |
| Sponza | Poids de la scène, figés | 29,79 | 29,79 | 29,79 | 29,79 | 29,79 | 29,79 |
| Jungle | En direct, poids aléatoires | 15,53 | 18,38 | 22,39 | 24,53 | 25,75 | 26,28 |
| Jungle | MLP des poids Sponza, tel quel | 17,98 | 21,89 | 23,86 | 25,32 | 26,03 | 26,42 |
| Jungle | Décodeur entraîné sur Sponza | 20,95 | 23,16 | 24,40 | 25,23 | 25,96 | 26,37 |
| Jungle | Décodeur entraîné sur les deux | 24,05 | 24,63 | 25,19 | 25,66 | 26,17 | 26,52 |
| Jungle | Poids de la scène, figés | 26,41 | 26,41 | 26,41 | 26,41 | 26,41 | 26,41 |

Un décodeur qui n’a vu que l’autre scène gagne 11,8 dB sur la première image de Sponza et 5,4 dB sur celle de Jungle, puis rejoint le mode en direct vers 60 images. Sur le parcours mobile, la moyenne passe de 22,02 à 23,11 dB sur Sponza et de 23,64 à 24,51 dB sur Jungle. La première image de Sponza garde une teinte verte, celle de l’éclairage de Jungle : avec une seule scène d’apprentissage, l’a priori est celui de cette scène. Le MLP doit continuer d’apprendre au taux 0,006. Figé, le décodeur finit 1,3 à 1,7 dB plus bas à 120 images, mesure faite à 12 000 étapes.

Le décodeur n’apporte rien quand la vue change en cours de route. Après 120 images sur une vue puis une coupe vers une zone jamais vue, les grilles et le MLP portent déjà la première vue. Sponza est la moyenne de trois coupes entre nef et arcades, Jungle de deux :

| Scène | État avant la coupe | 1 | 5 | 15 | 30 | 60 | 120 |
|---|---|---:|---:|---:|---:|---:|---:|
| Sponza | En direct | 15,59 | 16,62 | 19,97 | 23,18 | 26,32 | 28,05 |
| Sponza | Décodeur de l’autre scène | 15,44 | 16,45 | 20,25 | 23,94 | 27,08 | 28,36 |
| Sponza | En direct, EMA 0,9 | 15,72 | 17,91 | 22,02 | 25,29 | 27,42 | 28,27 |
| Sponza | En direct, 16 384 points | 15,48 | 17,14 | 20,47 | 23,65 | 26,97 | 28,69 |
| Sponza | Poids de la scène, Hybrid | 29,22 | 29,22 | 29,24 | 29,28 | 29,32 | 29,32 |
| Jungle | En direct | 21,42 | 21,79 | 23,11 | 24,45 | 25,67 | 26,23 |
| Jungle | Décodeur de l’autre scène | 22,36 | 22,54 | 23,62 | 24,76 | 25,72 | 26,24 |
| Jungle | Poids de la scène, Hybrid | 26,32 | 26,32 | 26,34 | 26,40 | 26,55 | 26,68 |

Quadrupler les points d’entraînement ne change pas l’arrivée : le cache est limité par ses deux pas d’optimisation par image, pas par le nombre de chemins. Une EMA à 0,9 rend 2 dB aux images 15 et 30. Repartir du décodeur au moment de la coupe donnerait les chiffres du départ à froid, 20,82 puis 26,16 dB à l’image 15 au lieu de 15,59 puis 19,97, au prix de l’oubli de la zone quittée. Ce redémarrage n’est pas implémenté.

Deux scènes ne permettent pas de conclure sur un décodeur universel. L’écart entre scène vue et scène jamais vue est de 2 à 3 dB sur la première image et disparaît vers l’image 30. Le pilote ne charge que Sponza et Jungle ; il faudrait une dizaine de scènes variées, intérieures et extérieures, pour mesurer un vrai a priori général. Les trois décodeurs sont dans `results/game/decoder`.

### Coût d’un chemin par pixel

Un débruiteur a besoin d’au moins un chemin par pixel à chaque image, quand le profil Jeu en trace 4 096. Le mode `paths` du pilote mesure le traceur non biaisé de RayXel, 6 rebonds, un échantillon par image, sur le parcours de test. Temps GPU médians en ms :

| Résolution | Un chemin par pixel, Sponza | Un chemin par pixel, Jungle | Image Jeu en direct, Sponza | Image Jeu en direct, Jungle |
|---|---:|---:|---:|---:|
| 640 × 640 | 7,15 | 5,08 | 4,11 | 4,11 |
| 960 × 540 | 8,66 | 7,07 | 4,66 | 5,03 |
| 1280 × 720 | 15,29 | 11,90 | 6,70 | 6,85 |
| 1920 × 1080 | 32,91 | 25,18 | 12,63 | 12,42 |

À 1080p, un chemin par pixel coûte à lui seul 25 à 33 ms, soit plus qu’une image à 60 Hz avant tout débruitage. À demi-résolution par axe, celle où le profil Jeu infère déjà, il coûte 7 à 9 ms et s’ajouterait aux 10 à 13 ms actuels. Le traceur plein écran revient à 12 à 16 ns par chemin ; les 4 096 chemins d’entraînement coûtent 0,6 à 0,8 ms, dominés par un coût fixe.

### Débruiteur général, prototype hors ligne

Le pilote capture maintenant des vues à moins de 32 spp. Par scène, 48 vues d’apprentissage et 8 de validation de 256 × 256 sont capturées à 1, 4 et 16 spp avec leur référence à 128 spp. Un petit U-Net PyTorch de 32 canaux ne reçoit que des entrées locales, lumière bruitée démodulée, normale, profondeur, rugosité et matériau, sans position. Il prédit les poids de cinq filtres 3 × 3 dilatés appliqués à la lumière bruitée. 3 000 étapes sur CPU, PSNR de l’image recomposée :

| Entraîné sur | Testé sur | 1 spp | 4 spp | 16 spp |
|---|---|---|---|---|
| Sponza | Sponza, validation | 16,24 → 24,07 | 18,79 → 24,60 | 23,55 → 24,94 |
| Jungle | Sponza, validation | 16,24 → 23,12 | 18,79 → 24,86 | 23,55 → 25,65 |
| Jungle | Jungle, validation | 24,07 → 29,26 | 28,74 → 32,09 | 34,63 → 34,18 |
| Sponza | Jungle, validation | 24,07 → 21,71 | 28,74 → 21,80 | 34,63 → 21,89 |

Sur ces mêmes vues de validation, le cache préentraîné par scène donne 30,45 dB sur Sponza et 28,38 dB sur Jungle, mais 21,34 dB sur les 32 vues de Jungle hors de la zone apprise.

Le débruiteur entraîné sur Jungle se transporte sur Sponza à 1 dB près. Celui entraîné sur Sponza détruit Jungle : il n’a vu que des images très bruitées et lisse tout. La généralisation dépend donc de la variété des données, pas de l’architecture. Sur l’intérieur de Sponza, un débruiteur spatial reste à 23 ou 24 dB à 1 spp, loin des 30 dB du cache convergé ; il plafonne à 16 spp parce que ce prototype filtre toujours sur cinq échelles. Sur Jungle, éclairée surtout en direct, il dépasse le cache dès 1 spp. Le coût GPU d’un tel réseau n’est pas mesuré : CyNNL n’a pas de noyaux de convolution.

### Correction par les échantillons tracés

`VkQualitySession` corrige maintenant l’image affichée avec les chemins que le moteur trace déjà pour l’apprentissage. `QualityFrame::correction` donne le nombre d’échantillons à utiliser, pris au début de `samples`. Rien d’autre n’est tracé. `radiance` et l’apprentissage ne changent pas : seuls `hdr`, `reconstructed` et `screenOutput` reçoivent l’écart.

Les échantillons sont trop peu nombreux pour être filtrés pixel par pixel. Ils sont cumulés dans des cellules carrées, en lumière démodulée linéaire, comme les cibles d’apprentissage :

- **Mark** note sur chaque pixel tracé où est son échantillon. Les pixels alternent en damier entre deux moitiés indépendantes.
- **Collect** reprojette les moyennes de l’image précédente par le vecteur de mouvement, en garde 31/32, puis ajoute les échantillons des pixels de la cellule. Un échantillon est ramené à l’ancre de sa cellule avec la différence que la prédiction fait elle-même entre les deux pixels, pour que le détail d’une cellule ne passe pas pour une erreur.
- **Smooth** filtre l’écart entre chaque moitié et la prédiction : passes 3 × 3 dilatées, pondérées par la normale, la distance au plan et le matériau, qui portent le poids des échantillons.
- **Gate** décide par région. Le produit des deux moitiés mesure l’écart réel, leur différence mesure le bruit. Trois passes sans arrêt aux bords moyennent ces deux grandeurs bien au-delà du filtre, et la force de la correction est `max(signal − bruit, 0) / (signal + bruit)`.
- **Correct** remonte au pixel par quatre cellules et écrit `image = cache + s · écart − (1 − a) · (cache − cache filtré)`. `a` retire le détail du cache là où la correction est grande devant la lumière.

Les cellules font 4 pixels de côté, 8 quand il y a moins d’un échantillon pour 16 pixels, et un seul pixel quand il y en a plus d’un pour deux. Le profil Jeu, 4 096 points, donne donc des cellules de 8. La limite était d’un pour 128 lors des mesures de ce document, où ce profil avait des cellules de 4 en 640 × 640. Dans Cyveyl, avec un échantillon pour 63 pixels, des cellules de 8 au lieu de 4 rendent 1,5 dB à l’image qui suit l’extinction d’une lampe et 4,8 dB à celle qui suit l’allumage. Les tampons occupent 460 octets par cellule et 4 par pixel, soit 68 Mo en 1920 × 1080 avec des cellules de 4. Les passes Smooth et Gate lisent neuf voisines par cellule et sont limitées par ces lectures : les lobes qu’elles filtrent sont stockés en demi-flottants.

La décision par région est le point qui a demandé le plus d’essais. Avec 1 % de pixels tracés, comparer les deux moitiés cellule par cellule laisse passer du bruit et fait perdre 5 à 7 dB à un cache déjà bon. Par région, un cache juste n’est pas touché.

#### Mesures dans le pilote

640 × 640, profil Jeu à 4 096 points d’apprentissage par image, RTX 3090. PSNR sur les images 1, 5, 15, 30, 60 et 120 après le changement. « Décodeur » part du décodeur de l’autre scène, « Poids de la scène » est le mode Hybrid. La variable `CYNDL_CORRECTION=1` du pilote corrige avec les points d’apprentissage, 1 % des pixels. `CYNDL_DENSE=16` ou `4` trace en plus un pixel sur 16 ou sur 4 pour la correction seule : l’apprentissage garde ses 4 096 points, pris dans ces échantillons.

| Scène | Cas | Échantillons de la correction | 1 | 5 | 15 | 30 | 60 | 120 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Sponza | Décodeur, après une coupe | Aucun | 15,40 | 16,31 | 20,05 | 23,77 | 26,99 | 28,37 |
| Sponza | Décodeur, après une coupe | Points d’apprentissage | 19,96 | 20,94 | 23,00 | 24,79 | 27,11 | 28,45 |
| Sponza | Décodeur, après une coupe | 1 pixel sur 16 | 21,53 | 22,37 | 24,19 | 25,83 | 27,54 | 28,48 |
| Sponza | Décodeur, après une coupe | 1 pixel sur 4 | 23,02 | 23,00 | 24,60 | 26,33 | 27,94 | 28,77 |
| Sponza | Décodeur, départ à froid | Aucun | 20,82 | 22,82 | 26,16 | 27,73 | 28,59 | 29,04 |
| Sponza | Décodeur, départ à froid | Points d’apprentissage | 22,67 | 24,19 | 26,52 | 27,80 | 28,56 | 29,06 |
| Sponza | Décodeur, départ à froid | 1 pixel sur 16 | 24,00 | 25,27 | 27,31 | 28,14 | 28,84 | 29,30 |
| Sponza | Décodeur, départ à froid | 1 pixel sur 4 | 24,77 | 25,40 | 27,50 | 28,58 | 29,13 | 29,50 |
| Sponza | Poids de la scène, après une coupe | Aucun | 29,22 | 29,22 | 29,24 | 29,28 | 29,32 | 29,31 |
| Sponza | Poids de la scène, après une coupe | Points d’apprentissage | 28,99 | 29,10 | 29,16 | 29,26 | 29,30 | 29,30 |
| Sponza | Poids de la scène, après une coupe | 1 pixel sur 16 | 29,09 | 29,14 | 29,25 | 29,33 | 29,40 | 29,39 |
| Sponza | Poids de la scène, après une coupe | 1 pixel sur 4 | 29,12 | 29,22 | 29,31 | 29,39 | 29,45 | 29,50 |
| Jungle | Décodeur, après une coupe | Aucun | 22,34 | 22,54 | 23,66 | 24,80 | 25,76 | 26,27 |
| Jungle | Décodeur, après une coupe | Points d’apprentissage | 22,58 | 22,89 | 23,85 | 24,88 | 25,75 | 26,27 |
| Jungle | Décodeur, après une coupe | 1 pixel sur 16 | 22,52 | 23,16 | 24,25 | 25,10 | 25,85 | 26,36 |
| Jungle | Décodeur, après une coupe | 1 pixel sur 4 | 23,28 | 23,95 | 24,71 | 25,32 | 25,91 | 26,39 |
| Jungle | Décodeur, départ à froid | Aucun | 20,95 | 23,16 | 24,41 | 25,24 | 25,96 | 26,38 |
| Jungle | Décodeur, départ à froid | Points d’apprentissage | 21,58 | 23,25 | 24,45 | 25,27 | 25,98 | 26,39 |
| Jungle | Décodeur, départ à froid | 1 pixel sur 16 | 21,85 | 23,62 | 24,63 | 25,47 | 26,10 | 26,50 |
| Jungle | Décodeur, départ à froid | 1 pixel sur 4 | 22,10 | 24,06 | 24,95 | 25,53 | 26,15 | 26,51 |
| Jungle | Poids de la scène, après une coupe | Aucun | 26,32 | 26,32 | 26,34 | 26,40 | 26,55 | 26,68 |
| Jungle | Poids de la scène, après une coupe | Points d’apprentissage | 26,23 | 26,28 | 26,33 | 26,41 | 26,55 | 26,69 |
| Jungle | Poids de la scène, après une coupe | 1 pixel sur 16 | 26,28 | 26,32 | 26,40 | 26,49 | 26,62 | 26,79 |
| Jungle | Poids de la scène, après une coupe | 1 pixel sur 4 | 26,24 | 26,35 | 26,44 | 26,52 | 26,64 | 26,80 |

Parcours de test en mouvement, moyenne des images mesurées, dans le même ordre :

| Scène | Poids | Aucun | Points d’apprentissage | 1 pixel sur 16 | 1 pixel sur 4 |
|---|---|---:|---:|---:|---:|
| Sponza | Décodeur | 23,11 | 23,42 | 23,93 | 24,17 |
| Sponza | Poids de la scène | 27,66 | 27,46 | 27,48 | 27,36 |
| Jungle | Décodeur | 24,52 | 24,70 | 24,86 | 25,03 |
| Jungle | Poids de la scène | 26,67 | 26,55 | 26,58 | 26,64 |

Avec les seuls points d’apprentissage, la correction rend 4,6 dB sur la première image quand le cache est franchement faux, comme à l’entrée d’une arcade sombre de Sponza. Quand l’erreur est modérée, comme sur Jungle, 1 % de pixels ne suffit pas à la distinguer du bruit et le gain est de 0,1 à 0,6 dB. Sur des poids de scène déjà bons, elle coûte 0,1 à 0,2 dB.

Un pixel sur 16 rend 6,1 dB sur la première image après une coupe dans Sponza, un sur 4 en rend 7,6 et reste devant jusqu’à l’image 120. Sur Jungle, il faut un pixel sur 4 pour gagner 0,9 à 1,4 dB sur les cinq premières images. À l’arrêt, les poids de la scène perdent encore 0,1 dB sur la première image, puis gagnent jusqu’à 0,2 dB. En mouvement, ils perdent toujours jusqu’à 0,3 dB.

#### Coût

Médiane des images 21 à 120 du parcours de Sponza, mode Hybrid, en millisecondes. « Chemins » est le traçage des échantillons, « Correction » la passe de CyNDL.

| Image | Échantillons | Cellules | Chemins | Correction | Image GPU |
|---|---|---:|---:|---:|---:|
| 640 × 640 | Aucun | | 0,60 | | 4,11 |
| 640 × 640 | Points d’apprentissage | 4 | 0,61 | 0,24 | 4,36 |
| 640 × 640 | 1 pixel sur 16 | 4 | 0,91 | 0,28 | 4,92 |
| 640 × 640 | 1 pixel sur 4 | 4 | 2,16 | 0,34 | 5,94 |
| 1 280 × 720 | Aucun | | 0,60 | | 6,82 |
| 1 280 × 720 | Points d’apprentissage | 8 | 0,60 | 0,32 | 6,87 |
| 1 280 × 720 | 1 pixel sur 16 | 4 | 1,46 | 0,61 | 8,64 |
| 1 280 × 720 | 1 pixel sur 4 | 4 | 4,20 | 0,80 | 11,66 |
| 1 920 × 1 080 | Aucun | | 0,61 | | 12,53 |
| 1 920 × 1 080 | Points d’apprentissage | 8 | 0,61 | 0,61 | 13,22 |
| 1 920 × 1 080 | 1 pixel sur 16 | 4 | 2,66 | 1,34 | 16,4 |
| 1 920 × 1 080 | 1 pixel sur 4 | 4 | 8,90 | 1,83 | 23,4 |

Un pixel sur 16 ajoute 1,8 ms en 720p et 3,9 ms en 1080p. Un pixel sur 4 ajoute 4,8 ms en 720p et 10,9 ms en 1080p, dont 8,3 ms de traçage : c’est lui qui limite maintenant, pas la correction. Les deux dernières images GPU en 1080p sont déduites de la série précédente, 16,95 et 23,93 ms, et du gain mesuré sur la passe ; un autre programme occupait la carte pendant la dernière série.

En 1080p à un pixel sur 4, la passe se répartit en 0,65 ms pour Collect, 0,33 pour les trois Smooth, 0,15 pour Gate et 0,64 pour Correct. Deux changements l’ont ramenée de 7,07 à 1,83 ms :

- Les cellules restent à 4 pixels quelle que soit la densité et prennent tous les échantillons de leurs pixels, au lieu de cellules de 2 pixels quatre fois plus nombreuses. Après une coupe, la qualité baisse de 0,1 à 0,3 dB.
- Les lobes filtrés sont stockés en demi-flottants, 64 octets par cellule au lieu de 116. Les passes Smooth passent de 0,76 à 0,33 ms, sans effet mesurable sur la qualité.

À très faible densité, 1 024 points en 640 × 640, des cellules de 8 donnent la même qualité que des cellules de 4 à 0,3 dB près dans les deux sens.

Côté session, `recordSelect` accepte plus de points que le lot d’apprentissage, et quand `correction` dépasse `points`, chaque point d’apprentissage prend à chaque image un autre échantillon parmi `correction / points`. RayXel n’est pas modifié : les copies du pilote et du Sandbox compilent `RenderSession.cpp` avec trois lignes changées, qui lèvent le plafond de 16 384 échantillons et agrandissent leurs tampons.

#### Avec plus d’échantillons

`tools/study_hybrid.py` reproduit la passe hors ligne, jusqu’à un chemin par pixel. Par vue, le pilote capture une référence à 256 spp et 16 tirages indépendants à 1 spp, en 384 × 384. Le cache apprend comme `VkQualitySession` et part du décodeur de l’autre scène. `--points` fixe le nombre de pixels tracés par image, 0 pour tous.

```powershell
python -B tools/study_hybrid.py capture $rx build/study-hybrid
python -B tools/study_hybrid.py run build/study-hybrid sponza --points 0
```

| Scène | Cas | Pixels tracés | 1 | 5 | 15 | 30 | 60 | 120 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Sponza | Après une coupe | Aucun, cache seul | 15,00 | 16,06 | 19,08 | 22,62 | 26,75 | 29,48 |
| Sponza | Après une coupe | 1 % | 18,03 | 19,64 | 21,33 | 23,38 | 26,13 | 29,28 |
| Sponza | Après une coupe | 25 % | 21,29 | 22,48 | 23,49 | 24,84 | 26,81 | 29,47 |
| Sponza | Après une coupe | Tous | 22,79 | 23,53 | 24,59 | 25,74 | 27,30 | 29,75 |
| Sponza | Poids de la scène, figés | Aucun, cache seul | 31,63 | 31,63 | 31,63 | 31,63 | 31,63 | 31,63 |
| Sponza | Poids de la scène, figés | 1 % | 31,31 | 31,37 | 31,44 | 31,48 | 31,54 | 31,49 |
| Sponza | Poids de la scène, figés | Tous | 31,60 | 31,70 | 31,78 | 31,77 | 31,80 | 31,79 |
| Jungle | Après une coupe | Aucun, cache seul | 22,40 | 22,71 | 23,65 | 24,80 | 26,34 | 27,62 |
| Jungle | Après une coupe | 1 % | 22,44 | 22,87 | 23,86 | 24,89 | 26,33 | 27,61 |
| Jungle | Après une coupe | 25 % | 22,96 | 23,55 | 24,31 | 25,15 | 26,41 | 27,62 |
| Jungle | Après une coupe | Tous | 24,76 | 25,47 | 25,89 | 26,35 | 27,21 | 28,14 |
| Jungle | Poids de la scène, figés | Aucun, cache seul | 27,81 | 27,81 | 27,81 | 27,81 | 27,81 | 27,81 |
| Jungle | Poids de la scène, figés | 1 % | 27,79 | 27,78 | 27,77 | 27,78 | 27,77 | 27,79 |
| Jungle | Poids de la scène, figés | Tous | 28,16 | 28,31 | 28,41 | 28,42 | 28,43 | 28,43 |

À 1 %, la simulation suit les mesures du pilote à 2 dB près. Avec un chemin par pixel, la première image après une coupe gagne 7,8 dB sur Sponza et 2,4 dB sur Jungle. Les poids de la scène, qui perdent 0,3 dB sur Sponza à 1 %, gagnent alors 0,2 dB sur Sponza et 0,6 dB sur Jungle. Sur Sponza à 1 %, la correction coûte jusqu’à 0,6 dB vers l’image 60, quand le cache rattrape des échantillons encore peu nombreux.

La simulation garde la caméra fixe après la coupe. Un chemin par pixel n’est pas essayé dans le moteur : il coûterait 25 à 33 ms de traçage en 1080p, et la correction filtrerait alors deux millions de cellules d’un pixel en cinq passes.

### Lecture

- Le décodeur est un gain gratuit pour le mode en direct : même format, même coût, meilleur départ. Il ne remplace pas les poids par scène, qui restent 4 à 14 dB devant sur la première image.
- L’arrivée dans une zone jamais vue ne se règle pas dans le cache. Ni le décodeur ni quatre fois plus de points n’y changent quoi que ce soit.
- La correction la règle en partie sans rien mémoriser. Avec les points d’apprentissage seuls, elle rend 4 dB sur les premières images là où le cache est très faux, pour 0,3 à 0,6 ms. Elle ne demande pas de réseau de débruitage.
- Elle est limitée par le nombre de chemins. Un pixel tracé sur 16 est le compromis mesuré : 6 dB sur Sponza après une coupe pour 1,8 ms en 720p et 3,9 ms en 1080p. Un pixel sur 4 donne 7,6 dB pour 4,8 ms en 720p et 10,9 ms en 1080p.
- La passe de correction ne limite plus : à un pixel sur 4, le traçage coûte quatre à cinq fois plus qu’elle. Le prochain gain est du côté des chemins, ou d’une scène où l’erreur est modérée, comme Jungle, qui ne profite qu’à un pixel sur 4.

## Tester Hybrid dans RayXel Sandbox

Double-cliquer sur [Tester-Hybrid.cmd](../Tester-Hybrid.cmd) pour ouvrir Sponza dans le Sandbox interactif à 1280 × 720. La touche **Page bas** passe de Sponza à Jungle. **Page haut** revient à Sponza. Le menu Scènes permet aussi de les sélectionner. La commande `Tester-Hybrid.cmd jungle` démarre directement sur la pyramide.

La barre de titre affiche **Hybrid corrige 1/16** et le compteur de mises à jour. Utiliser les flèches pour se déplacer, le clic gauche maintenu pour tourner autour de la cible et la molette pour zoomer. **Début** rétablit le cadrage. **F** suspend ou reprend l’apprentissage. **X** recharge les poids initiaux de la scène et relance l’apprentissage. **Entrée** désactive ou réactive [la correction par les échantillons tracés](#correction-par-les-échantillons-tracés), et le mot `corrige` du titre suit. Par défaut, un pixel sur 16 est tracé pour elle. **Retour arrière** change cette densité : un pixel sur 4, puis les seuls points d’apprentissage, puis de nouveau un pixel sur 16. Le titre affiche `1/16` ou `1/4`. Les mises à jour restent en mémoire. Les autres scènes et les profils incompatibles utilisent l’initialisation habituelle de RayXel.

Un mot de plus choisit le départ, dans n’importe quel ordre avec la scène :

| Commande | Titre | Départ |
|---|---|---|
| `Tester-Hybrid.cmd sponza` | Hybrid | Poids entraînés sur la scène, MLP figé |
| `Tester-Hybrid.cmd sponza decodeur` | Decodeur | MLP entraînés sur l’autre scène, grilles vierges, tout apprend |
| `Tester-Hybrid.cmd sponza direct` | Direct | Poids aléatoires, le mode en direct de RayXel |

Le mot `brut` démarre l’un de ces trois modes sans la correction, par exemple `Tester-Hybrid.cmd sponza decodeur brut`. Le mot `dense4` trace un pixel sur 4 pour la correction, `points` n’utilise que les points d’apprentissage.

En mode décodeur, Sponza reçoit le décodeur entraîné sur Jungle et Jungle celui entraîné sur Sponza ; toute autre scène au profil Jeu reçoit celui des deux scènes. **X** repart du départ choisi, ce qui permet de revoir les premières images. Les trois modes prennent les bornes de la zone jouée quand la scène a des poids propres.

Le [script de construction](../tools/build_rayxel_hybrid.py) compile les sources du Sandbox, de NeuralHub et de RenderSession dans `build/rayxel-hybrid` avec la bibliothèque locale CyNDL. Le dépôt RayXel et son exécutable habituel restent inchangés. Pour reconstruire cette variante après la compilation des bibliothèques décrite plus bas, lancer `python -B tools/build_rayxel_hybrid.py ../../Rayxel` dans le terminal développeur Visual Studio x64. Les commandes `Tester-Hybrid.cmd sponza --present-test` et `Tester-Hybrid.cmd sponza --scene-test` vérifient la présentation et les changements de scène dans une fenêtre masquée.

## Entraînement réel

Par scène, 64 vues d’apprentissage et 8 vues de validation de 96 × 96 pixels donnent 589 824 points d’apprentissage et 73 728 de validation, fond compris. Les cibles HDR proviennent du path tracing local de RayXel, 6 rebonds et 128 chemins par pixel. Les huit trajectoires d’apprentissage, les deux de validation et le parcours de test sont distincts. Les 120 poses du test diffèrent toutes des 72 poses d’entraînement et de validation. Ces vues partagent la géométrie de chaque scène. Le ciel de Jungle est explicitement noir pour garder uniquement le soleil du fichier RXS.

Les temps L4 cumulent les étapes de calcul, lectures de blocs comprises, hors validation, préparation, transferts et sauvegardes. PyTorch 2.14.1+cu130, calcul mixte FP16 et FP32, 4 096 points par étape, 16 384 000 tirages avec remise par scène, pic alloué de 108 Mio par processus. La métrique est la [MSE logarithmique masquée des sorties EMA](pretraining.fr.md#résultats-sur-données-synthétiques). Les valeurs des deux scènes ne sont pas directement comparables, notamment à cause du fond.

| Scène | Initiale | 1 000 | 2 000 | 3 000 | 4 000 | Meilleure | Temps | Points/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Sponza | 0,656663 | 0,014587 | 0,009024 | 0,007544 | 0,007078 | 0,007078 | 54,73 s | 299 334 |
| Jungle | 0,115819 | 0,012132 | 0,011121 | 0,010572 | 0,010079 | 0,010067 | 56,28 s | 291 140 |

Les checkpoints locaux de chaque palier, dont l’arrêt à 500, ont été relus et leurs historiques vérifiés. Les deux reprises finales partent de 3 000. Sur Sponza, le dernier intervalle de 100 étapes améliore le score de 0,08 %. Sur Jungle, aucun des trois derniers intervalles ne bat 3 700. J’ai arrêté chaque pilote à 4 000 et sélectionné le meilleur palier sur les seules vues de validation. Le contrôle local CPU FP32 de Jungle a obtenu 0,010251 à 3 800. Les fichiers livrés proviennent de la L4. Aucune mesure T4.

Les blocs train et validation compressés représentent 53,6 Mo pour Sponza et 40,2 Mo pour Jungle. Les fichiers de scènes, les textures, le dépôt et les références de test restent locaux. Le serveur colabconnect a servi pour tous les accès au notebook. La vérification finale porte sur les identifiants, types et sources des 65 cellules existantes. La cellule de bilan est `1fcf6e81046e`. La session n’a pas été redémarrée.

## Rendu sur un parcours indépendant

Profil Jeu 3, Balanced, échelle 2, affichage 640 × 640, grille GI, 4 096 points, 1 spp et 2 pas par image pour les modes en ligne et Hybrid. Captures de référence à 256 spp pour les images 1, 29, 30, 119 et 120. Les trois modes sont relancés avec et sans stabilisation. La transformation fixe vaut √(x/(1+x)) pour x positif. La MAE HDR utilise le signal linéaire. Les tableaux suivants utilisent la stabilisation active.

| Scène | Mode | PSNR 1 / 30 / 120 en dB | SSIM 1 / 30 / 120 | MAE HDR 1 / 30 / 120 |
|---|---|---|---|---|
| Sponza | En ligne | 11,06 / 20,60 / 26,19 | 0,242 / 0,463 / 0,655 | 0,34540 / 0,06030 / 0,02238 |
| Sponza | Figé | 24,88 / 26,37 / 28,93 | 0,715 / 0,720 / 0,715 | 0,04547 / 0,03770 / 0,01817 |
| Sponza | Hybrid | 24,87 / 26,33 / 28,57 | 0,715 / 0,718 / 0,709 | 0,04522 / 0,03580 / 0,01862 |
| Jungle | En ligne | 14,43 / 23,48 / 25,88 | 0,416 / 0,740 / 0,843 | 0,11350 / 0,02446 / 0,01466 |
| Jungle | Figé | 24,17 / 24,94 / 26,87 | 0,761 / 0,796 / 0,869 | 0,02065 / 0,01865 / 0,01264 |
| Jungle | Hybrid | 24,18 / 24,89 / 26,83 | 0,761 / 0,795 / 0,868 | 0,02066 / 0,01872 / 0,01275 |

La reprojection compare la variation du résidu face au path tracing après rejet des désocclusions. Une erreur plus faible indique un meilleur accord temporel. La couverture est la fraction de l’image conservée. L’image 1 n’a pas de prédécesseur.

| Scène et paire | En ligne | Figé | Hybrid | Couverture | Baisse en figé |
|---|---:|---:|---:|---:|---:|
| Sponza 29 → 30 | 0,02263 | 0,02110 | 0,02108 | 61,7 % | 6,8 % |
| Sponza 119 → 120 | 0,01749 | 0,01735 | 0,01733 | 76,3 % | 0,8 % |
| Jungle 29 → 30 | 0,01803 | 0,01748 | 0,01751 | 23,0 % | 3,1 % |
| Jungle 119 → 120 | 0,01963 | 0,01942 | 0,01935 | 14,9 % | 1,1 % |

**Limites.** La réduction du scintillement est modeste sur les pixels retenus. Le fond noir et les feuillages de Jungle réduisent fortement la couverture. Les marches de la pyramide présentent encore des ombres trop claires. Les références PT restent bruitées. Sur trois contrôles indépendants à 256 spp en 96 × 96, la MAE HDR entre deux graines varie de 0,00612 à 0,00649 sur Sponza et de 0,00104 à 0,00154 sur Jungle. Ces contrôles ne donnent pas un seuil de significativité à 640 × 640. Les variations de soleil et le transfert entre scènes restent à étudier.

Sans stabilisation, le figé conserve à l’image 120 un PSNR de 28,81 dB contre 26,30 en ligne pour Sponza et de 26,76 contre 25,89 pour Jungle. Les détails avec et sans stabilisation figurent dans les mesures Sponza (`../results/game/sponza/hd/comparison.json`) et les mesures Jungle (`../results/game/jungle/hd/comparison.json`).

## Coût du rendu

Médianes de trois moyennes calculées sur les images 6 à 120, sans lecture des images et avec stabilisation. Les FPS GPU correspondent à 1 000 divisé par la durée GPU. Les FPS du pas de rendu incluent la soumission CPU, hors présentation et chargement. Ces mesures concernent le pilote sans fenêtre sur la même RTX 3090. La durée CyNDL comprend les mises à jour lorsqu’elles sont actives.

| Scène | Mode | CyNDL en ms | Image GPU en ms | FPS GPU | FPS du pas |
|---|---|---:|---:|---:|---:|
| Sponza | En ligne | 3,195 | 5,160 | 193,8 | 184,5 |
| Sponza | Figé | 2,018 | 3,077 | 325,0 | 308,9 |
| Sponza | Hybrid | 3,194 | 5,141 | 194,5 | 185,8 |
| Jungle | En ligne | 2,847 | 5,019 | 199,3 | 189,7 |
| Jungle | Figé | 1,594 | 2,703 | 370,0 | 355,0 |
| Jungle | Hybrid | 2,852 | 5,029 | 198,8 | 188,5 |

Un second essai isole l’inférence. Le témoin apprend en ligne pendant 120 images, puis rejoue le parcours avec ses poids verrouillés. Sur Sponza, sa passe CyNDL coûte 1,996 ms contre 1,926 ms avec les poids L4 figés. Sur Jungle, elle coûte 1,649 ms contre 1,594 ms. Les plages des répétitions se recouvrent. Aucune hausse mesurée de la médiane face à ce témoin, sans garantie sur d’autres scènes. Des poids aléatoires verrouillés dès le départ donnent 1,762 ms et 1,428 ms dans la première série. Ils ne produisent pas un éclairage appris. Voir les séries Sponza (`../results/game/sponza/hd/timings.json`) et Jungle (`../results/game/jungle/hd/timings.json`).

## Contrôles de conversion

Le test de parité porte sur les 9 216 points de la première vue d’apprentissage de chaque scène. Les deux fichiers v5 pèsent chacun 1 043 228 octets. Les empreintes de `best.bin` et de `resume.pt` ont été comparées à celles calculées dans CyMotion. Les erreurs ci-dessous sont absolues et indiquent le maximum puis la moyenne.

| Scène | FP32 → v5, HDR | C++ rechargé / PyTorch CPU, lobes HDR | C++ / Vulkan, HDR composé |
|---|---|---|---|
| Sponza | 0,003878 / 0,00002174 | 2,38 × 10⁻⁶ / 1,67 × 10⁻⁸ | 0,009200 / 0,0001717 |
| Jungle | 0,000405 / 0,00000487 | 2,83 × 10⁻⁷ / 5,74 × 10⁻⁹ | 0,0007155 / 0,00002942 |

Les deux réseaux chargés en Hybrid évoluent dès la première mise à jour. Le chargement figé garde les mêmes prédictions. Le test Vulkan utilise `recordUpload` pour chaque tête. Les cinq tests CTest et le test Python de reprise, du format et des métriques passent.

## Reproduire les deux pilotes

Suivre d’abord la [compilation locale](pretraining.fr.md#reproduction-locale) et produire le dossier `fixture`. Le pilote est propre à la version RayXel présente ici. Il réutilise ses en-têtes, bibliothèques, shaders, `compile_commands.json` et `build.ninja` sous `build/win64-clang-release`. [build_rayxel_pilot.py](../tools/build_rayxel_pilot.py) crée des copies instrumentées de RenderSession et NeuralHub sous `build/pilot` dans CyNDL. Elles ajoutent les lectures GPU, les tuiles de référence, un décalage d’indice des chemins PT et le choix des poids. Le script s’arrête si les points de modification du moteur ont changé. Aucun fichier moteur n’est édité.

Dans le même terminal développeur PowerShell, exécuter une fois par scène dans une sortie neuve.

```powershell
$rx = '../../Rayxel'
$env:PATH = "$rx/build/win64-clang-release;$env:PATH"
$env:RAYXEL_VULKAN_DEVICE_NAME = 'NVIDIA GeForce RTX 3090'
python -B tools/build_rayxel_pilot.py $rx
$scene = 'sponza' # ou 'jungle'
$extra = @()
if ($scene -eq 'jungle') { $extra = @('--jungle') }
$p = "build/repro-game/$scene"
$exe = 'build/pilot/pilot.exe'
python -B tools/sponza_pilot.py plan $p @extra
& $exe $rx "$p/capture.txt" $p capture @extra
python -B tools/sponza_pilot.py prepare $p
& $exe $rx "$p/hd/capture.txt" "$p/hd" capture @extra
```

Le manifeste décrit les 72 vues autorisées pour l’apprentissage et la validation. Le parcours de test est défini dans `hd/movie.txt`. Les fichiers de contrôle dans `hd` sont des suites de 25 blocs de 16 384 lignes contiguës, réservées à l’évaluation locale. Les références et les rendus utilisent la même caméra primaire. Le modèle reçoit le diffus direct aligné par échantillon. Le contrôle `prepare` compare les bornes, la direction vers la caméra, les identifiants de pixels et les doublons PT. Le lecteur valide le format, la finitude, les intensités et le découpage. Les poses de test n’entrent jamais dans le choix du checkpoint.

**Reprise sur la L4.** Utiliser exclusivement colabconnect sur `http://127.0.0.1:8420/mcp`, notebook et identifiant `CyMotion`. Vérifier le rattachement et l’état du noyau à chaque connexion, puis suivre les [étapes synthétiques](pretraining.fr.md#reproduction-dans-cymotion) pour initialiser le script et la fixture. Dans la section de la scène, exécuter la cellule 1. Avec `files.upload_file`, déposer sous `/content/cyndl_game_v5_01a28bf8/$scene/` le manifeste original, `transfer.json` et `points0.z` à `points8.z`. Exécuter la cellule 2 pour vérifier les empreintes et reconstituer les blocs. Les cellules 3 à 7 correspondent aux paliers 500, 1 000, 2 000, 3 000 et 4 000. Poursuivre au-delà de 1 000 si la validation progresse. Les lots contiennent 4 096 points. Le score est recalculé toutes les 100 étapes. La cellule 8 vérifie les empreintes du checkpoint et du meilleur export.

Conserver localement `best.bin`, `resume.pt` et `report.json` du dossier distant `sun` pour Sponza ou `pyramid` pour Jungle via `files.download_file`. Après perte de VM, restaurer les mêmes données et remettre `resume.pt` et `best.bin` dans le dossier du calcul. Utiliser uniquement le palier suivant avec `--resume`. Pour poursuivre au-delà de 4 000, augmenter le total recherché. Le score minimal peut précéder le dernier checkpoint. Les fichiers de points et les checkpoints utilisés ici restent disponibles localement dans `results/game/<scène>`.

Pour une reproduction locale sur CPU, la commande équivalente est `python -B tools/game.py --fixture build/repro-game/fixture --data $p --out "$p/cpu" --steps 500 --interval 100`. Ajouter `--resume` au palier suivant et ajuster le nombre total d’étapes. Les calculs CPU utilisent FP32 et produisent des poids différents.

**Conversion et comparaison.** Placer les trois fichiers L4 dans `$p/step4000`, puis exécuter les commandes suivantes. Le dernier argument du test Vulkan est le fichier de bornes de la scène, lu indépendamment du modèle.

```powershell
New-Item -ItemType Directory -Force "$p/selected" | Out-Null
Copy-Item -LiteralPath "$p/step4000/best.bin" -Destination "$p/selected/ema.bin"
& build/pretrain/cyndl-game.exe convert "$p/selected/ema.bin" "$p/selected/model.cyndl" "$p/train0_0.bin"
python -B tools/game.py --fixture build/repro-game/fixture --data $p --out "$p/selected" --verify "$p/selected/model.cyndl"
& build/pretrain/cyndl-tests-quality-vk.exe 3090 "$p/selected/model.cyndl" "$p/train0_0.bin" "$p/bounds.txt"
python -B tools/rayxel_benchmark.py $p --rayxel $rx
python -B tools/sponza_pilot.py evaluate "$p/hd"
python -B tools/sponza_report.py $p 4000
```

`hd/comparison.json` contient les mesures des six parcours avec sorties de contrôle. `hd/timings.json` isole les répétitions sans lecture d’image, avec les mesures GPU et les durées des pas de rendu. La page HTML est autonome et affiche le même calcul de couleur que les métriques. Les valeurs sont calculées sur les tampons flottants avant quantification des PNG. La documentation du [format v5 et du mode Hybrid](pretraining.fr.md#modèle-poids-et-intégration) détaille les contraintes de chargement.
