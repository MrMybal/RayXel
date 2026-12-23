# CyNDOF 0.1.0 · Expérimental

Première distribution des sources sous [licence MIT](LICENSE). Le manuel bilingue utilise CyDoc 0.2.0. Les interfaces CPU et Vulkan facultative ciblent CyNNL 0.4.x. Les captures utilisent CNF1 et les fichiers de modèles CNDF v1.

## Non publié

Corrections de l’audit du 22 décembre 2026. Les captures CNF1 et les modèles CNDF v1 ne changent pas, les poids fournis restent valables.

- **B1, un déplacement lent ne rend plus floue une image nette.** L’historique était lu au pixel le plus proche. Un mouvement de 0,4 px par image mélangeait donc une image décalée à la nouvelle : 16 à 23 % du contraste d’une texture de 6 pixels disparaissait, dans les deux modes. Il est maintenant interpolé (Catmull-Rom, ou bilinéaire au bord d’une autre surface) entre des pixels de la même surface, ce qui laisse 1 à 2 %. En Realtime, une couche nette (rayon jusqu’à 0,5 px) n’a plus d’historique : le résultat est l’entrée, et `nearHistory` ou `farHistory` y vaut 0. **Les résultats changent** avec historique quand le mouvement n’est pas un nombre entier de pixels, et dans le plan net.
- **B2, un pixel sans profondeur ne bave plus sur le GPU.** `Resolve.slang` prenait la profondeur 0 pour un objet collé à l’objectif, avec le flou maximal, alors que le contrat dit « indisponible ». Un tel pixel reste maintenant intact et n’atteint pas ses voisins, comme sur le CPU. **Les résultats GPU changent** là où la profondeur vaut 0. Les shaders qui incluent `CyNDOF.slang` peuvent renvoyer la nouvelle constante `ndNoDepth` depuis `ndCoc` pour obtenir ce comportement ; ceux qui ne la renvoient jamais ne changent pas. Vérifié sur une RTX 3090 par le nouveau test `gpu`. SPIR-V à recompiler.
- **O1, le coût GPU suit le flou.** Chaque pixel lisait tous ses voisins jusqu’au plafond, même dans une image nette. Avec la nouvelle mémoire facultative `VkFrame::work` (`workBytes()`, environ 1 Mio en 1080p, 21 Mio quand les blocs de 4 pixels servent), `record` cherche d’abord ce qui peut atteindre chaque tuile de 8 pixels, et les pixels nets s’arrêtent là. Au-delà de `VkFrame::exactRadius` (8 px par défaut), le filtre lit des blocs de 2 puis 4 pixels : la lumière est conservée, le bord du bokeh est un peu plus doux et un point peut se décaler de 1,5 px au plus. Sur une RTX 3090 en 1080p, filtre analytique :

  | Plafond | Image nette | Objet proche sur un sixième | Tout est flou |
  |---|---|---|---|
  | 7 px | 1,3 à 0,13 ms | 1,3 à 0,37 ms | 2,2 à 2,6 ms |
  | 12 px | 3,5 à 0,23 ms | 3,5 à 0,69 ms | 3,8 à 2,8 ms |
  | 24 px | 11,4 à 0,31 ms | 11,9 à 0,56 ms | 15,3 à 1,5 ms |
  | 64 px | 82 à 0,33 ms | 81 à 2,3 ms | 110 à 7,7 ms |

  **API** : le layout du pipeline demande `VkSession::pushBytes` (84) octets de push constants au lieu de 68, et `Resolve.spv` est à recompiler. Sans mémoire de travail, les résultats ne changent pas. Les shaders qui incluent `CyNDOF.slang` et appellent `ndSpatial` gardent leurs résultats et leur coût ; `ndGather` est la nouvelle entrée pour ceux qui savent ce qui atteint un pixel.
- **O2, un filtre CPU plus rapide.** La distance et la forme des lames viennent d’une table au lieu de `hypot`, `atan2` et `cos` pour chaque voisin, chaque tuile de 8 pixels connaît le flou proche qui l’atteint vraiment, et les lignes sont réparties sur les fils de CyNNL. `prepare` en 640x360 passe de 335 à 56 ms avec un disque et de 1342 à 55 ms avec 6 lames sur un fil, puis 19 ms sur 8 fils. Les résultats sont identiques au bit près, quel que soit le nombre de fils. `CpuSession` utilise donc les fils de CyNNL, ou l’exécuteur de l’hôte : `cynnl::setThreadCount(1)` ou `CYNNL_THREADS=1` garde tout sur le fil appelant.
- **A1, le filtre GPU est comparé au CPU.** Le test `gpu` exécute `Resolve.slang` avec des profondeurs nulle, infinie, très proche et en pente autour du point, 0 et 3 à 7 lames, des points lumineux au bord, 1, 2 et 4 tirages, avec et sans les modèles. Le plus grand écart vaut 2 % de la tolérance du contrat. Un défaut a été trouvé et corrigé : avec des lames, le CPU réduisait le poids du pixel lui-même quand son rayon était inférieur à 1 px. **Les résultats CPU changent** légèrement à cet endroit.
- `VkSession` peut recevoir les fonctions du périphérique de l’hôte (`VolkDeviceTable`, dernier argument du constructeur) au lieu des fonctions globales de volk.
- **B3, le bokeh d’un objet proche a la bonne orientation.** Devant le point, l’image de l’ouverture est tournée d’un demi-tour. Le filtre la dessinait comme pour l’arrière-plan, ce qui se voit avec un nombre impair de lames : le recouvrement avec des rayons tracés passe de 83 à 99 % avec 5 lames et de 90 à 98 % avec 7. **Les résultats changent** sur CPU et sur GPU pour les objets proches avec un nombre impair de lames. SPIR-V à recompiler.
- **B4, un enregistrement qui échoue garde le fichier précédent.** `saveModel` et `writeCapture` écrivaient directement dans le fichier final : une coupure ou un disque plein laissait un modèle ou une capture illisible à la place du bon. Ils écrivent maintenant `<nom>.part` à côté, puis le renomment. Les formats ne changent pas.

## Limites connues

- Le modèle Realtime manque la cible de 10 % de gain spatial et augmente l’erreur temporelle médiane sur les deux scènes réservées.
- Avec historique, le modèle par tirage réduit l’erreur logarithmique de 13,99 à 33,22 % face au témoin analytique sur les deux séquences synthétiques. À 1 tirage sans historique, la médiane temporelle augmente.
- Le jeu d’apprentissage utilise une visibilité analytique et une lumière directe. Le transport indirect, le verre et les scènes réelles restent à évaluer.
- `Resolve.slang` est vérifié sur une RTX 3090 et sur une puce Radeon intégrée, sans les couches de validation. Le premier essai RayXel a dépassé son délai, pour une raison encore inconnue : à cette taille, le filtre prend moins d’une milliseconde. Les intégrations aux moteurs restent à vérifier sur GPU et expérimentales.

[Prise en main](README.fr.md) · [Mesures](results/metrics.csv) · [English](VERSION.md)
