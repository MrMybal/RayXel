# CyNDL 0.3.0

[English](VERSION.md) · [README](README.fr.md) · [MIT](LICENSE)

Les sources déclarent la version 0.3.0 dans [CMake](CMakeLists.txt). Elles exigent CyNNL 0.4.x, par exemple la [0.4.0](https://github.com/MrMybal/CyNNL/tree/e2d1a90b2505ab5409361ef04d010060493e0131). Le lecteur hors ligne est généré avec CyDoc 0.2.0.

## Modes d’éclairage

- Le modèle classique expose deux lobes RVB. Les fichiers utilisant la direction de vue emploient le format v1. L’encodage expérimental de la direction réfléchie utilise le format v2.
- Le format de qualité v3 ajoute la transmission, avec un réseau commun ou deux réseaux séparant le diffus des reflets et de la transmission. Le profil guidé ajoute des cibles diffuses directes et indirectes en v4, puis un réseau diffus indépendant de la vue en v5.
- Le profil Vulkan guidé accepte une reconstruction temporelle, un guide de réflexion et les options GTAO et SSGI. Le moteur fournit les échantillons de la scène, le mouvement et les estimations facultatives des sondes.
- La session de qualité Vulkan accepte plusieurs images en vol. Le moteur lui signale un changement de lumière, pour que la correction par les échantillons tracés suive le nouvel éclairage.

## Depuis la 0.3.0

Ces changements gardent le numéro de version, le format des poids et celui des données d’entraînement.

- En Half et Quarter, le chemin classique évalue séparément chaque pixel qu’aucun point de basse résolution ne peut éclairer. Les câbles et les poteaux devant le ciel étaient noirs par endroits. `reconstruct` attend maintenant ces prédictions après celles de l’image réduite, dans l’ordre de la nouvelle fonction `thinPixels`. En Vulkan, elles comptent dans `VkOptions::maxInferBatchSize` : au-delà, ces pixels restent noirs, comme avant. Cela coûte 0,14 ms en 1080p sur une RTX 3090.
- La session Quality retrouve un objet mobile dans l’image précédente si l’hôte fournit le nouveau tampon `QualityFrame::displacement`, aussi en argument de `recordSelect`. Il est facultatif : sans lui, un objet qui se déplace de plus de deux pixels environ par image perd toujours son historique. Les surfaces fixes vues de façon rasante gardent maintenant le leur, 100 % au lieu de 9 % sur un sol de 15 à 40 m, sans rien changer dans l’hôte.
- Une session Quality occupe 172 octets par pixel en Half au lieu de 328, hors réseaux, et 240 en Full. Soit 341 Mio au lieu de 649 en 1080p, et la passe de résolution prend 1,0 ms au lieu de 2,0 sur une RTX 3090. L’historique est en demi-flottants, et les tampons d’inférence suivent le nombre de prédictions : le premier `recordLighting` les alloue et ils peuvent grandir ensuite. `deviceBytes` les suit.
- Une surface ou un échantillon non fini ne coûte plus qu’une image à la session Quality. Il pouvait laisser une tache durable dans l’historique. `hdr` et `radiance` le montrent encore dans cette image, pas `reconstructed`.
- `save` signale un instantané qui n’a pas pu remplacer le fichier de ce nom. Elle revenait comme si elle avait réussi, avec l’ancien fichier toujours en place.
- L’appareil doit avoir `scalarBlockLayout` activé : les programmes utilisent la disposition scalaire. `Headless` le demande maintenant, et a besoin du CyNNL qui a `HeadlessHostOptions::scalarBlockLayout`.

## Limites

Les profils de qualité exigent OnlineLive. Les poids sauvegardés servent à l’inférence. Ils ne contiennent pas l’état de l’optimiseur. Le profil et l’encodage doivent correspondre au chargement. Les effets en espace écran peuvent perdre des contributions hors champ. La comparaison d’images en vue fixe ne permet pas de juger la stabilité en mouvement.

La distribution source contient des exemples de préréglages. RayXel et Cyveyl sont des applications distinctes. Leurs exécutables et les modèles entraînés ne font pas partie de cette distribution.

[Signaler un problème](https://github.com/MrMybal/CyNDL/issues) en précisant le modèle, le moteur, la résolution et les étapes de reproduction.
