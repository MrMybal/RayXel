# Cy3DGNE 0.1.0

Statut : distribution des sources. Ce dépôt ne fournit pas de version binaire
empaquetée pour cette version. CyDoc 0.2.0 désigne l'outil documentaire ;
CyNNL 0.4+ est une dépendance distincte.

## Disponible dans les sources

- Amélioration CPU en C++20 et sérialisation des modèles.
- Amélioration Vulkan 1.3/Slang optionnelle dans un contexte possédé par l'hôte.
- Résidus bornés à 13 canaux depuis une pyramide G-buffer à quatre niveaux et
  48 caractéristiques.
- Réglages indépendants de structure/tonalité, historique et mélange de modèles.
- CLI de distillation CPU/GPU, scène de démonstration et exports du benchmark.
- Manuel hors ligne anglais/français généré avec CyDoc 0.2.0.

## Non publié

Corrections de l'audit du 22 décembre 2026. Le format `.cy3dgne` ne change pas et
les modèles existants se chargent toujours.

- **B1, le réseau suit la luminosité de la scène.** Les résidus additifs sont des
  quantités de lumière absolues, apprises sur une scène d'une luminosité donnée :
  avec un éclairage dix fois plus faible, les corrections dépassaient l'image et
  la plupart des pixels devenaient négatifs. `GbufferView` et `VkGbufferViews` ont
  un nouveau champ, `exposureScale` (1 par défaut) : le facteur qui ramène
  `baseColorHDR` à la luminosité de l'entraînement, en pratique l'exposition de
  l'hôte avant la compression tonale. Les caractéristiques, le mode analytique, la
  composition, l'historique et la perte d'entraînement l'utilisent, sur processeur
  comme sur GPU ; la sortie reste dans l'unité de l'entrée. L'erreur relative est
  alors la même de ×0,01 à ×100. Il se trouve à côté de `depthToMeters` et non dans
  `EnhanceParams`, car la pyramide, l'extraction des caractéristiques et la perte
  ne reçoivent que les vues. **L'hôte doit le renseigner** : avec la valeur par
  défaut, une scène sombre reste fausse.
- **B1, la sortie n'est jamais négative.** La composition s'arrête à 0, avec ou
  sans `exposureScale` (la restitution exacte de l'entrée ne change pas). **Les
  résultats changent** pour les pixels qui étaient négatifs. La perte
  d'entraînement garde la valeur d'avant cette limite, pour qu'une prédiction
  négative conserve un gradient. `composeEnhancedPixel` a un nouveau dernier
  argument, `exposureScale`, qui vaut 1 par défaut ; la fonction Slang a une
  surcharge.
- **B2, un pixel non valide reste à sa place.** Une valeur NaN ou infinie du
  G-buffer entrait dans les résidus, puis dans l'historique, qui la répandait : un
  pixel à l'image 2 donnait 3 843 pixels non valides à l'image 23. Le mode
  analytique était touché par tous les champs ; le mode neuronal aussi, par la
  profondeur et la normale. Toute valeur non finie est maintenant remplacée quand
  elle est lue, sur processeur et dans les shaders (règles dans
  `cy3dgne/core/types.hpp`), un historique non fini est ignoré, et la sortie est
  toujours finie. Un ciel à profondeur infinie donne exactement la même image qu'un
  ciel à 1 000 km. Les caractéristiques du chemin CoopMat, qui n'étaient pas
  vérifiées, sont couvertes aussi. **Les résultats changent** seulement pour les
  entrées non valides et les profondeurs de plus de 1 000 km. La restitution exacte
  recopie toujours son entrée.
- **O1, les résidus GPU prennent deux fois moins de mémoire.** Les quatre buffers de
  résidus d'une session Vulkan contiennent des demi-flottants : 32 octets par pixel
  au lieu de 64. Une session passe de 328 à 200 octets par pixel (680 à 414 Mo en
  1080p, 2,7 à 1,7 Go en 4K). Les facteurs sont stockés par leur écart à 1, là où les
  demi-flottants sont les plus précis : sur 60 images en mouvement, avec un poids de
  l'historique allant jusqu'à 0,98, l'image s'écarte de la version 32 bits d'au plus
  0,06 pas d'affichage de 1/255. Les passes sont aussi plus rapides : en 1080p sur une
  RTX 3090, 0,47 ms au lieu de 0,85 pour la stabilisation et 0,20 au lieu de 0,30 pour
  la composition. **Le contenu de `rawResidualsBuffer()` et de
  `stabilizedResidualsBuffer()` change** : un `PackedResidual` par pixel, à lire avec
  `unpackResidual()` en C++ ou `cy3dgneUnpackResidual()` en Slang. La session
  processeur garde des résidus sur 32 bits.
- **A1, l'entraînement sur des images d'un moteur.** Nouveau fichier `.cy3pair` : le
  G-buffer d'une image et sa référence, écrit avec `saveTrainingPair()` et lu par
  `cy3dgne-train --pairs` et `--val-pairs` (fichiers ou dossiers ;
  `cy3dgne/train/training_pair.hpp`). Les pixels de référence non finis, ou exclus
  par `w <= 0`, ne sont pas appris. Pendant l'entraînement, l'éclairage de la scène
  varie de ×0,01 à ×100 (`DistillConfig::lightMin`, `lightMax` ; `--light-min`,
  `--light-max`). Sur une vue non apprise et à ×0,01, sans exposition donnée par
  l'hôte, l'erreur relative passait avant de 1 (image de départ) à 421 ; elle passe
  maintenant à 0,28. **Les résultats changent :**
  - un modèle entraîné par l'outil diffère d'avant et perd environ 2 dB à
    l'éclairage de ses images d'entraînement (27,5 dB au lieu de 29,5 ; image de
    départ : 21,7). Si l'hôte donne toujours un `exposureScale` correct, une plage
    plus étroite, par exemple `--light-min 0.25 --light-max 4`, en rend l'essentiel
    (29,1 dB) ;
  - 2 000 étapes par défaut au lieu de 250 (environ 5 s sur une RTX 3090, 30 s sur
    processeur) ;
  - les mesures du bilan, de `DistillReport` et du fichier `.cy3dgne` sont
    maintenant la moyenne sur des vues de validation, jamais apprises. La scène
    incluse garde une vue à part ; `--pairs` garde sa dernière paire, sauf si
    `--val-pairs` est donné. `DistillReport::validationViewCount` vaut 0 quand aucune
    vue n'est à part, et `neuralTrainingView` donne l'ajustement à une vue apprise ;
  - `evaluateQualityMetrics()` accepte un `exposureScale`, 1 par défaut ;
    `GbufferStorage` porte `depthToMeters` et `exposureScale` ;
  - la scène incluse écrit des normales en **espace vue**, comme le demande le
    contrat du G-buffer. Elle écrivait des normales monde : **les modèles entraînés
    avant sur cette scène ont appris une mauvaise convention et sont à réentraîner**.
- **B3, la stabilisation continue quand la caméra avance vite près d'une surface.** La
  profondeur de l'historique était comparée à la profondeur actuelle : à 6 m/s,
  30 i/s et 2 m d'un mur, tout l'historique était rejeté ; à 60 i/s, la moitié.
  Nouveaux champs `GbufferView::previousDepth` et `VkGbufferViews::previousDepth`,
  calculés par `previousDepthTransform()` (`cy3dgne/core/temporal.hpp`) depuis la
  caméra actuelle et la précédente : l'historique est comparé à la profondeur que le
  point avait dans la caméra précédente. Le bruit restant est alors celui d'une caméra
  immobile (0,755 du bruit brut au lieu de 1 ; 0,748 à l'arrêt). Une surface qui se
  déplace avec la caméra reste acceptée. Par défaut, la caméra est supposée
  immobile : **un hôte qui ne donne rien garde son résultat précédent, et le défaut**.

## Limites connues

- Aucun modèle entraîné sur les images d'un moteur n'est encore fourni : le moteur
  doit d'abord capturer les paires.
- Le SSIM du bilan est non standard.
- Les voies GPU dépendent des fonctions activées et de la compatibilité du modèle.
- Les paquets CyNNL installés sans `cynnl::vk_headless` omettent les tests Vulkan
  et les benchmarks. L'intégration des sources fournit cette cible.
- Aucune compatibilité binaire ni certification de plateforme n'est déclarée ici.

Ces notes ne contiennent pas de liste distincte de défauts confirmés. Signalez
les problèmes reproductibles dans [GitHub Issues](https://github.com/MrMybal/Cy3DGNE/issues).
