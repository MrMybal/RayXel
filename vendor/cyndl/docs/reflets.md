# CyNDL 0.2.0 · Reflets en mouvement

**Décision du 15 décembre 2026 — garder V par défaut.** Sur la RTX 3090, remplacer la direction vers la caméra par la direction réfléchie améliore la sphère aux rugosités 0,2 et 0,5 en mouvement. À 0,5, le gain de 50,5 % sur la sphère s’accompagne d’une hausse de 24,7 % de l’erreur du panneau. Aux deux rugosités les plus faibles, aucun des deux objets n’atteint l’objectif de 20 % de réduction. R reste une option de recherche. Le résultat ne justifie pas encore de tester l’atténuation directionnelle C.

La mesure porte sur des surfaces métalliques opaques. Le verre de RayXel, sa réfraction et les autres matériaux avancés restent à valider séparément. La copie intégrée de RayXel est inchangée.

## Reflet mobile à résolution native

Chaque case de la colonne Δ compare les moyennes des trois graines, après moyenne temporelle par graine. Les valeurs négatives favorisent R. La dernière colonne donne les extrêmes des trois écarts appariés. L’erreur locale est exprimée en HDR linéaire et les objets sont évalués séparément pour éviter qu’un reflet très intense masque les autres.

| Surface | Rugosité | RMSE V | RMSE R | Δ R/V | Étendue entre graines |
|---|---:|---:|---:|---:|---:|
| Sphère | 0,02 | 117,923 | 117,897 | −0,02 % | −0,5 % à +0,9 % |
| Sphère | 0,08 | 22,610 | 22,993 | +1,7 % | +0,9 % à +2,6 % |
| Sphère | 0,20 | 3,127 | 2,786 | −10,9 % | −15,8 % à −4,8 % |
| Sphère | 0,50 | 0,371 | 0,183 | −50,5 % | −54,2 % à −47,1 % |
| Panneau | 0,02 | 720,366 | 723,747 | +0,5 % | −1,1 % à +2,0 % |
| Panneau | 0,08 | 98,898 | 99,800 | +0,9 % | −2,0 % à +6,7 % |
| Panneau | 0,20 | 7,596 | 7,341 | −3,4 % | −13,6 % à +9,9 % |
| Panneau | 0,50 | 0,269 | 0,335 | +24,7 % | −0,4 % à +68,5 % |

Sur les murs diffus, le plus grand écart moyen défavorable en mouvement est de +1,0 % en Full, sous le seuil de 5 %. Les résultats du panneau à 0,5 varient sensiblement entre graines. Trois répétitions suffisent pour ce premier tri, pas pour établir qu’une variante est universellement meilleure.

## Précision, stabilité et angles réservés

Le tableau suit la sphère à rugosité 0,20, proche du métal de validation initial. Sur les images mobiles, la colonne « Pic » indique la distance moyenne du pixel le plus brillant au maximum de référence. « Variation » mesure la norme du changement du vecteur d’erreur de position entre deux vues mesurées. La dernière colonne utilise des poids figés sur les quatre angles inédits.

| Échelle | Entrée | RMSE fixe | RMSE mobile | P95 luminance mobile | Pic (px) | Variation (px) | RMSE angles inédits |
|---|---|---:|---:|---:|---:|---:|---:|
| Full | V | 0,847 | 3,127 | 0,211 | 3,83 | 2,19 | 3,408 |
| Full | R | 0,974 | 2,786 | 0,220 | 3,54 | 2,35 | 3,383 |
| Half | V | 0,857 | 3,133 | 0,212 | 3,90 | 2,20 | 3,399 |
| Half | R | 0,987 | 2,792 | 0,221 | 3,73 | 2,51 | 3,383 |
| Quarter | V | 1,086 | 3,204 | 0,215 | 4,34 | 2,73 | 3,388 |
| Quarter | R | 1,172 | 2,860 | 0,224 | 3,78 | 2,42 | 3,385 |

La référence mobile a un P95 moyen de 0,220. Sur cette sphère en Full, la réduction d’erreur de 10,9 % en mouvement se réduit à 0,8 % sur les angles réservés. La variation de l’erreur de position augmente de 7,2 % en mouvement.

### Images à exposition identique

À l’image 160, le reflet sur le métal très lisse reste trop large sur la sphère et se décale sur le panneau. Le damier vu dans la sphère est mal reproduit par les deux variantes. Voici les PNG de la graine 17 en Full.

| Cas | Référence 64 spp | Entrée V | Entrée R |
|---|---|---|---|
| En mouvement, rugosité 0,02 | ![pt](../results/reflections/r2_s17_f160_pt.png) | ![V1](../results/reflections/r2_s17_f160_V1.png) | ![R1](../results/reflections/r2_s17_f160_R1.png) |
| Angle inédit, rugosité 0,20 | ![pt](../results/reflections/r20_s17_f259_pt.png) | ![V1](../results/reflections/r20_s17_f259_V1.png) | ![R1](../results/reflections/r20_s17_f259_R1.png) |

## Temps GPU de l’éclairage sur RTX 3090

Pour chaque direction et chaque échelle, le tableau donne la médiane des 12 médianes de série et la médiane des 12 P95, en millisecondes par image. Les discussions de seuils portent sur les médianes. Les colonnes de temps regroupent les quatre rugosités et les trois graines.

| Mode | Échelle | V médiane | R médiane | Δ R/V | V P95 | R P95 |
|---|---|---:|---:|---:|---:|---:|
| Online | Full | 1,255 | 1,261 | +0,4 % | 2,602 | 2,644 |
| Online | Half | 0,753 | 0,784 | +4,2 % | 1,557 | 1,526 |
| Online | Quarter | 0,670 | 0,699 | +4,4 % | 1,480 | 1,407 |
| Figé | Full | 0,611 | 0,727 | +19,0 % | 1,397 | 1,672 |
| Figé | Half | 0,203 | 0,204 | +0,5 % | 0,212 | 0,211 |
| Figé | Quarter | 0,124 | 0,125 | +0,8 % | 0,128 | 0,133 |

Le surcoût médian reste inférieur à 10 % en Online. Il dépasse ce seuil en Full figé sur cette série. Les temps par répétition sont dispersés et les poses figées ne totalisent que 28 mesures par série. Cet écart ne permet pas d’attribuer 19 % de coût au seul produit scalaire.

- La première session a pris 50,75 s à créer à froid. La seconde a réutilisé le cache de pipelines et a pris 8,60 ms. Les deux utilisent CoopVec pour l’inférence et CoopMat pour l’apprentissage.
- Chaque session déclare 28 526 816 octets de buffers locaux. Les deux réseaux et les buffers partagés représentent 80 384 448 octets. La lecture utilise 23 068 672 octets de buffers hôte. Ces chiffres excluent le pilote, les pipelines, les éventuels arrondis d’allocation et les buffers de transfert temporaires. Ils ne mesurent pas le pic de VRAM du processus.
- Les 12 séries ont tracé 6 291 456 chemins de départ pour l’apprentissage, partagés entre V et R. Les références ont demandé 4 227 858 432 chemins, séparés du rendu. Le contrôle préalable de parité ajoute 14 208 chemins de référence Vulkan et 3 552 chemins CPU. Les rayons secondaires et de visibilité ne sont pas inclus dans ces comptes de chemins de départ. Le rendu figé lance zéro rayon.
- Les 24 entraînements ont effectué leurs 512 mises à jour chacun, sans étape ignorée. La RMSE HDR maximale entre inférence CPU et Vulkan sur les trois échelles vaut 0,000341 pour V et 0,000284 pour R. Le contrôle utilise les mêmes surfaces d’entrée, des poids transférés du CPU et une image de 48 × 37.

[Mesures par image](../results/reflections/metrics.csv) · [Moyennes par graine](../results/reflections/summary.csv) · [Temps par passe](../results/reflections/timings.csv) · [Journal](../results/reflections/run.txt)

## Protocole reproductible

Dans un terminal de développement, construire CyNDL comme dans le [README](../README.md), puis lancer une seule instance sur la carte choisie. Le dossier de sortie doit être neuf ou vide.

```powershell
build/vk/cyndl-bench.exe --device "RTX 3090" --reflections results/reflections
./tools/summarize-reflections.ps1 -Directory results/reflections
```

Le fichier `STOP` dans le dossier de sortie arrête la boucle avant l’image suivante. La création initiale des pipelines peut prendre du temps avant le premier contrôle. Une interruption au clavier est aussi possible. Le programme attend la fin de chaque soumission et fait une pause de 4 ms par image. Les temps proviennent des horodatages GPU à l’intérieur des soumissions.

- Scène analytique à 512 × 512 pixels. Le devant de la grande boîte sert de panneau métallique. La sphère dorée et le panneau ont la même rugosité. Une source ponctuelle fixe les éclaire, sans soleil direct. La scène de validation historique garde ses propres réglages.
- OnlineLive Balanced, EMA 0,985 comme dans RayXel, 256 images, 2 048 points stratifiés par image, un chemin par point, six rebonds au maximum et deux mises à jour par lot. Les graines 17, 43 et 97 déterminent les poids initiaux et le tirage des chemins. Un seul lot est tracé et partagé par les deux réseaux à chaque image. L’ordre V/R alterne. Chaque réseau repart de zéro pour chaque couple graine et rugosité.
- Caméra immobile jusqu’à l’image 128. Elle va de 0 à +0,8, puis à −0,8 et revient à 0 en 128 images. L’erreur est relevée à 128, puis toutes les huit images. Une fois les poids figés, les quatre abscisses −0,6125, −0,1875, +0,1875 et +0,6125 sont au milieu de pas de la trajectoire, sans apprentissage à ces positions.
- Les trois échelles sont évaluées en commençant par Full. Half et Quarter réutilisent les mêmes poids de la même image. La référence à 64 chemins par pixel et six rebonds utilise une séquence pseudo-aléatoire distincte, commune à V et R. Aucun chemin de référence ne sert à l’entraînement. Les captures PNG utilisent toutes la courbe `sqrt(max(x,0)/(1+max(x,0)))`. Les mesures utilisent le HDR linéaire avant cette courbe.
- À chaque vue, les premières intersections redéfinissent les masques de sphère, de panneau et de murs. L’erreur locale est une RMSE RVB dans un disque de rayon 8 pixels autour du maximum de luminance de la référence, limité à la surface. Le contrôle diffus utilise la RMSE des murs entiers. Le P95 de luminance est calculé sur chaque masque entier. Les positions des maxima et la variation du vecteur d’erreur entre deux vues mesurées sont exprimées en pixels. Ce dernier indicateur inclut le bruit du maximum de référence.
- Le temps Online additionne pour chaque image le traçage commun, les deux mises à jour et le rendu de l’échelle choisie. Il exclut les autres échelles, la création du G-Buffer, les copies CPU, les PNG et la référence. Les huit premières images sont exclues des temps. En mode figé, sept mesures par angle suivent une chauffe. Le modèle reste en mémoire avec l’optimiseur pour cet essai. Ces coûts ne représentent pas une image complète de RayXel.

## Adaptations RayXel

1. Synchroniser les sources, en-têtes et shaders du fournisseur `vendor/cyndl` depuis la même version. Recompiler tous les consommateurs de `Config`, `TraceOptions` et les SPIR-V, dont les constantes de passe occupent désormais 128 octets.
2. Dans `src/neural/NeuralHub.cpp`, passer le choix à `NeuralHub::ensureNdl` et renseigner `options.config.direction` avant la construction du modèle CPU et de la session Vulkan. Ajouter la direction à la clé de réutilisation `sameModel` et aux clés de cache des poids. Un changement de convention nécessite une nouvelle session et de nouveaux poids.
3. Dans `shaders/rayxel/lighting/NeuralDeferred.slang`, conserver `g.view = normalize(-s.posAndDepth.xyz)` et la normale unitaire dans le même repère. La réflexion s’effectue uniquement au moment de remplir les canaux 3 à 5. Conserver V pour le Fresnel. Les chemins qui envoient directement des entrées préencodées doivent suivre la convention du modèle.
4. Continuer à charger les poids v1 comme V. À la restauration, valider la configuration attendue avec `CpuNdlSession::load(path, expectedConfig)`. La v2 ajoute le schéma de direction avant les poids. Aucun changement de profil matériau, de cible, de perte ou de budget ne fait partie de cet essai.
