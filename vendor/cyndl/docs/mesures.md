# Mesures locales de CyNDL

Tests du 15 décembre 2026 sous Windows x64, compilation Release MSVC, Slang 2026.23.1 et CyNNL 0.4.0. Les deux périphériques exposent Vulkan 1.4. Les résultats concernent ces pilotes et cette scène. La Radeon est le GPU intégré nommé `AMD Radeon(TM) Graphics`.

## Comparaison avec le path tracer

**Temps GPU par image en millisecondes.** À 1080p sur la RTX 3090, CyNDL Balanced Half prend 1,53 ms avec le modèle figé et 2,70 ms en Online, apprentissage inclus. Le path tracer à 64 échantillons par pixel prend 50,31 ms, soit respectivement 32,8 et 18,7 fois plus de temps. La comparaison des erreurs figure sous les deux tableaux de temps.

### Path tracing sur tous les pixels

Chaque colonne indique le nombre d’échantillons par pixel (spp). Le champ `trace_ms` du [banc initial](benchmarks.csv) couvre uniquement les cibles d’apprentissage sur 1,5 % des pixels.

| GPU | Sortie | 1 spp | 4 spp | 16 spp | 64 spp | 256 spp |
|---|---|---:|---:|---:|---:|---:|
| RTX 3090 | 1080p | 0,83 | 3,18 | 12,61 | 50,31 | 203,00 |
| RTX 3090 | 1440p | 1,47 | 5,64 | 22,37 | 120,83 | 370,81 |
| Radeon intégrée | 1080p | 43,50 | 170,05 | 678,02 | 2 717,48 | 10 949,53 |
| Radeon intégrée | 1440p | 77,38 | 302,10 | 1 205,60 | 4 831,37 | 19 456,56 |

### CyNDL Balanced

**Baked** utilise le [modèle conditionné](../results/final/balanced.cyndl) de 8 192 pas et ne trace aucun rayon à l’exécution. **Online rendu** couvre la préparation, l’inférence et la composition. **Online total** mesure directement toute la séquence, y compris les 31 104 ou 55 296 chemins d’apprentissage et les deux mises à jour du réseau. Les deux dernières colonnes donnent le rapport entre le temps du path tracer à 64 spp et celui de CyNDL.

| GPU | Sortie | Échelle | Baked | Online rendu | Online total | 64 spp / Baked | 64 spp / Online total |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 1080p | Full | 5,04 | 3,52 | 5,04 | 10,0 × | 10,0 × |
| RTX 3090 | 1080p | Half | 1,53 | 1,17 | 2,70 | 32,8 × | 18,7 × |
| RTX 3090 | 1080p | Quarter | 0,58 | 0,50 | 2,01 | 87,4 × | 25,0 × |
| RTX 3090 | 1440p | Full | 8,91 | 6,17 | 8,98 | 13,6 × | 13,5 × |
| RTX 3090 | 1440p | Half | 2,68 | 2,01 | 4,82 | 45,1 × | 25,1 × |
| RTX 3090 | 1440p | Quarter | 0,95 | 0,80 | 3,61 | 127,5 × | 33,5 × |
| Radeon intégrée | 1080p | Full | 366,63 | 352,35 | 414,43 | 7,4 × | 6,6 × |
| Radeon intégrée | 1080p | Half | 121,42 | 118,90 | 179,21 | 22,4 × | 15,2 × |
| Radeon intégrée | 1080p | Quarter | 41,35 | 48,65 | 112,51 | 65,7 × | 24,2 × |
| Radeon intégrée | 1440p | Full | 632,25 | 619,88 | 727,63 | 7,6 × | 6,6 × |
| Radeon intégrée | 1440p | Half | 228,05 | 213,21 | 311,14 | 21,2 × | 15,5 × |
| Radeon intégrée | 1440p | Quarter | 87,52 | 87,29 | 196,04 | 55,2 × | 24,6 × |

Full, Half et Quarter divisent les deux dimensions de l’inférence par 1, 2 et 4. La composition reste à pleine résolution. Ainsi, à 1080p, Half lance le réseau sur 960 × 540 positions puis restitue 1 920 × 1 080 pixels. Les médianes de cette série indépendante peuvent différer des sommes de médianes par passe du banc initial.

### Erreur par rapport à la référence à 256 spp

Une valeur plus petite indique un écart moyen plus faible. Pour Online, le banc réinitialise le réseau à chaque échelle et mesure l’erreur à la trentième image. Les temps de calcul restent des médianes par image.

| GPU | Sortie | 1 spp | 4 spp | 16 spp | 64 spp | Baked Half | Online Half à 30 |
|---|---|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 1080p | 0,22392 | 0,12581 | 0,06296 | 0,03031 | 0,02927 | 0,02854 |
| RTX 3090 | 1440p | 0,22401 | 0,12584 | 0,06299 | 0,03030 | 0,02924 | 0,02784 |
| Radeon intégrée | 1080p | 0,22392 | 0,12581 | 0,06296 | 0,03031 | 0,02930 | 0,14633 |
| Radeon intégrée | 1440p | 0,22401 | 0,12584 | 0,06299 | 0,03030 | 0,02927 | 0,14129 |

Sur la RTX 3090, à 1080p, le path tracer à 1 spp prend 0,83 ms. Son erreur de 0,2239 est nettement plus élevée que les 0,0293 de Baked Half. À 64 spp, l’erreur du traceur descend à 0,0303.

Sur la Radeon à 1080p, Baked Half prend 121,42 ms, soit 22,4 fois moins de temps que le path tracer à 64 spp. Online Half atteint une erreur de 0,1463 à l’image 30, contre 0,0293 en Baked. Le rapport de temps Online sur cette carte doit donc être lu avec cette différence de qualité. Le test utilise l’entraînement CoopMat par défaut et de plus grands lots que la validation à 240 × 144. Cette comparaison ne permet pas à elle seule d’isoler la cause de l’écart.

### Protocole

Les chiffres proviennent des deux séries complètes avec SPIR-V externe sur RTX 3090 et embarqué sur Radeon. La répétition supplémentaire sur la RTX a été interrompue et ses données sont exclues. Le banc `--compare-pt` réutilise la même caméra fixe, le même G-Buffer et le même soleil de midi, lampe éteinte. Les deux méthodes partent de la première surface visible et écrivent une image HDR à la résolution de sortie. Le path tracer analytique de CyNDL utilise Vulkan Compute avec huit rebonds au maximum, sans débruitage ni accumulation temporelle. Il ne fait appel à aucune unité matérielle d’intersection de rayons. Les chiffres caractérisent ce shader et cette scène.

- Les horodatages GPU excluent la création des pipelines, la génération du G-Buffer, les copies vers le CPU, la mesure de qualité et l’affichage. Le coût initial du baking est exclu.
- Pour chaque résolution, le GPU exécute d’abord au moins 750 ms de path tracing à 1 spp. À 1, 4 et 16 spp ainsi que pour CyNDL, cinq images de chauffe précèdent la médiane de 61 images sur la RTX et de neuf sur la Radeon.
- À 64 et 256 spp, le banc chauffe une bande puis prend la médiane de trois images complètes. Pour limiter la durée d’une soumission, le banc choisit la hauteur des bandes à partir du coût à 1 spp. Il additionne les temps GPU de toutes les bandes réellement calculées, sans extrapolation. Chaque pixel conserve sa graine globale. Un contrôle à 49 × 27 compare les rendus en une et deux passes avant les mesures.
- Les erreurs sont des RMSE RVB après la courbe `sqrt(max(x,0)/(1+max(x,0)))`, par rapport au rendu 256 spp de la même carte à la même résolution. Les chemins des rendus de 1 à 64 spp sont inclus dans la référence, ce qui réduit leur écart mesuré. Une RMSE proche ne garantit pas le même aspect. Le path tracing laisse du bruit tandis que le réseau peut lisser les reflets et les ombres.

Le [CSV des 12 configurations](comparaison-pt.csv) contient les temps, les erreurs et les rapports de temps. Dans les colonnes `pt…_over_…`, un rapport supérieur à 1 indique que CyNDL est plus rapide. Les journaux détaillent la hauteur des bandes et les répétitions à 64 et 256 spp sur [RTX 3090](../results/pt-rtx3090.txt) et [Radeon](../results/pt-radeon.txt).

## Coût GPU en millisecondes

Le [CSV](benchmarks.csv) fournit les 36 mesures avec le détail du traçage, des deux pas d’entraînement, de la préparation, de l’inférence et de la composition. Les colonnes ci-dessous additionnent les médianes de préparation, inférence et composition. Le traçage et l’apprentissage de l’image courante sont mesurés séparément. Le profiler de CyNNL utilise les timestamps Vulkan après cinq images de chauffe par configuration. La série NVIDIA contient 21 images et la série AMD neuf. Des compilations de pipelines se déroulaient aussi sur le CPU. Ces mesures ne couvrent ni la rastérisation du G-Buffer, ni les transferts vers le CPU, ni la création des pipelines.

| GPU | Preset | Sortie | Full | Half | Quarter |
|---|---|---|---:|---:|---:|
| RTX 3090 | Balanced | 1080p | 4,09 | 1,20 | 0,51 |
| RTX 3090 | Balanced | 1440p | 7,16 | 2,06 | 0,81 |
| RTX 3090 | Lite | 1080p | 2,39 | 0,78 | 0,37 |
| RTX 3090 | Lite | 1440p | 3,25 | 1,28 | 0,60 |
| RTX 3090 | Ultra | 1080p | 5,01 | 1,42 | 0,56 |
| RTX 3090 | Ultra | 1440p | 8,93 | 2,45 | 0,91 |
| Radeon intégrée | Balanced | 1080p | 350,34 | 126,15 | 50,76 |
| Radeon intégrée | Balanced | 1440p | 640,77 | 250,02 | 106,28 |
| Radeon intégrée | Lite | 1080p | 152,60 | 70,14 | 33,45 |
| Radeon intégrée | Lite | 1440p | 272,13 | 126,95 | 71,62 |
| Radeon intégrée | Ultra | 1080p | 456,96 | 161,75 | 59,07 |
| Radeon intégrée | Ultra | 1440p | 788,60 | 266,00 | 96,49 |

Balanced Half à 1080p sur la RTX 3090 prend 0,119 ms de préparation, 0,782 ms d’inférence CoopVec et 0,297 ms de composition. Online ajoute 0,055 ms pour 31 104 chemins et 1,472 ms pour deux pas CoopMat. Le total séquentiel des cinq postes atteint 2,72 ms. À 1440p, les 55 296 chemins correspondent toujours à 1,5 % des pixels et dépassent la plage indicative de 16 384 à 32 768 chemins. La Radeon emploie CoopMat pour les deux opérations. Cette implémentation ne permet pas de viser 60 images par seconde sur cette puce aux résolutions testées.

## Rendu de validation

La commande `cyndl-bench --device 3090 --frames 21 --dump-images results/final --steps 8192` a rendu la scène à 480 × 270. Les références emploient 256 chemins par pixel avec huit rebonds au maximum. Le test Online utilise 1 944 pixels stratifiés par image, deux pas de mise à jour et l’EMA à 0,90. La référence du soir allume la lampe et déplace le soleil dès l’image 31.

| Image | 1 | 5 | 15 | 30 | 31 | 35 | 45 |
|---|---:|---:|---:|---:|---:|---:|---:|
| RMSE après courbe d’affichage | 0,1310 | 0,0707 | 0,0453 | 0,0351 | 0,1818 | 0,1057 | 0,0626 |

À l’image 30, la RMSE Quarter atteint 0,0368. Le contraste moyen du damier en vert vaut 0,2933 en Full et 0,2938 en Quarter. Il s’agit du contraste entre texels clairs et sombres voisins sur le sol. La reconstruction conserve la texture mais adoucit les contours des ombres et les reflets. L’Online ne récupère pas entièrement le point lumineux sur la sphère à l’image 45.

Le modèle Balanced figé de 521 644 octets a été entraîné sur la RTX 3090 avec des lots de 4 096 échantillons, deux chemins par échantillon et 128 horaires possibles. Les quatre rendus d’évaluation n’utilisent aucun chemin de référence pour l’inférence. Les références de comparaison sont calculées séparément.

| Heure normalisée | Lampe | RMSE | Image |
|---:|---|---:|---|
| 0,34375 | éteinte | 0,02570 | `cyndl_baked_sunrise_0rt.ppm` |
| 0,46875 | éteinte | 0,03160 | `cyndl_baked_day_0rt.ppm` |
| 0,65625 | éteinte | 0,02783 | `cyndl_baked_sunset_0rt.ppm` |
| 0,65625 | allumée | 0,02384 | `cyndl_baked_lamp_on_0rt.ppm` |

La planche locale `results/comparison.png` place à gauche la référence et à droite CyNDL. De haut en bas figurent Online Full à midi, Online Quarter à midi, Online après le changement de lumière, puis les modèles figés au lever, au coucher et avec la lampe. Les images du banc restent en PPM P6 dans `results/final/`. Le damier atteste la remodulation à pleine résolution. Les défauts résiduels du modèle figé sont particulièrement visibles sur le petit reflet du soleil et la tranche éclairée de la grande boîte.

### Choix du backend de baking sur la Radeon 1002:164e

Sur la Radeon intégrée avec pilote Vulkan 2.0.353, le premier modèle Balanced de 640 pas a produit une RMSE de 0,328 au lever du soleil. Sa relecture sur CPU a confirmé le défaut. Un essai contrôlé avec les mêmes cibles, 4 096 chemins de départ par lot, deux échantillons par cible et un contrôle à 0,46875 avec lampe a donné les valeurs suivantes.

| Pas | RMSE CoopMat | RMSE FP16 |
|---|---:|---:|
| 1 | 0,12606 | 0,12675 |
| 50 | 0,08899 | 0,09149 |
| 200 | 0,06128 | 0,04888 |
| 800 | 0,43832 | 0,03469 |

CyNDL sélectionne donc l’apprentissage GPU FP16 en mode conditionné sur cette puce pour les réseaux de largeur 64. La précaution s’étend à Ultra, dont la largeur est identique. Ce résultat ne permet pas de conclure à un défaut général de CoopMat ou des autres GPU AMD. La sélection explicite par `VkOptions::trainBackend` reste prioritaire. L’inférence et le mode Online utilisent toujours le choix de CyNNL.

La suite de régression finale a entraîné un modèle Balanced distinct par carte pendant 640 pas, puis l’a sauvegardé et rechargé pour les quatre comparaisons. Les deux modèles font 521 644 octets. Ces résultats à 240 × 144 se distinguent du modèle de démonstration à 8 192 pas.

| Carte | Lever du soleil | Jour | Coucher du soleil | Lampe allumée |
|---|---:|---:|---:|---:|
| RTX 3090 | 0,03757 | 0,04683 | 0,03767 | 0,03037 |
| Radeon intégrée | 0,03855 | 0,04594 | 0,03701 | 0,03028 |

## Parité numérique

Le test compare en HDR linéaire une session Lite entraînée sur CPU puis transférée au GPU. Chaque case donne la plus grande RMSE parmi les résolutions testées. La voie inline BDA est contrôlée en Full. L’appel images lit trois textures et écrit le diffus sur un texel.

| GPU | FP16 | DP4a | CoopMat | CoopVec | Inline FP16 | Inline CoopVec |
|---|---:|---:|---:|---:|---:|---:|
| RTX 3090 | 0,000064 | 0,00175 | 0,000252 | 0,000259 | 0,000063 | 0,000259 |
| Radeon intégrée | 0,000064 | 0,00175 | 0,001149 | indisponible | 0,000063 | indisponible |

Les tests CPU ont aussi été exécutés sous MSVC et clang-cl. Les erreurs quadratiques moyennes sont calculées dans l’espace HDR linéaire sur la petite scène de CI. Online passe de 0,2830 à 0,0862. Le modèle conditionné passe de 0,5564 à 0,3752 sur l’heure exclue de l’apprentissage. Ces MSE ne se comparent pas directement aux RMSE après courbe d’affichage.

## Stabilité et adaptation

Pour le test à 240 × 144, chaque image apporte 518 chemins stratifiés. Les deux sessions démarrent avec la même graine et reçoivent les mêmes conditions. La variation temporelle est la moyenne des RMSE entre images adjacentes aux images 21 à 30, pendant que la scène est fixe.

| Carte | Variation avec EMA | Variation sans EMA | Erreur à 45 avec EMA | Erreur à 45 sans EMA |
|---|---:|---:|---:|---:|
| RTX 3090 | 0,00736 | 0,02270 | 0,07815 | 0,07287 |
| Radeon intégrée | 0,00760 | 0,02338 | 0,07753 | 0,07096 |

L’EMA amortit les variations d’environ un facteur trois sur cette scène. Après le changement brutal, elle conserve plus longtemps la trace de l’éclairage précédent. La voie images donne un écart RGB d’environ 0,0000284 sur chaque carte. La voie indirecte a également servi à l’inférence et à une mise à jour dont le nombre d’échantillons est relu sur le GPU.
