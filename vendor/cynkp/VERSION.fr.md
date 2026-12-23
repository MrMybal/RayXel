# CyNKP 0.1.0

Distribution des sources. Cette version désigne le projet CMake ; CyNNL 0.4 et l’outil de documentation CyDoc 0.2.0 ont leurs propres versions.

## Contenu

- Référence CPU et implémentation optionnelle Vulkan/Slang pour la super-résolution temporelle, le débruitage natif et leur traitement conjoint.
- Repli analytique et moteurs neuronaux, modèles Tiny/Balanced/Ultra, outil d’entraînement C++ et format `.cynkp` version 1.
- Entraînement scindé CyNNL (apparu en 0.3, compilé contre la 0.4) avec gradients de sortie externes, règles KPN communes à l’inférence et à l’entraînement, validation sur séquence synthétique distincte.
- Manuels hors ligne en anglais et français, guides de compilation et d’intégration.

## Non publié

Corrections de l’audit du 2026-12-22. Format `.cynkp` inchangé ; les modèles existants restent valides.

- **B1, une entrée invalide ne noircit plus l’image.** Un seul pixel infini devenait NaN, puis l’historique le gardait et l’étendait à 40 % de l’image ; une profondeur de ciel infinie faisait de même aussitôt. Les valeurs non finies sont maintenant remplacées à la lecture, sur CPU et sur GPU : couleur, profondeur, distance d’impact spéculaire, mouvement, masque réactif, normale et rugosité (règles dans `FrameInputs`). Une profondeur de ciel infinie est permise, et ce ciel garde ses vecteurs de mouvement. Un historique non fini est abandonné. Les résultats ne changent pas pour des entrées finies.
- **B2, avancer vers une surface garde son historique.** Le test de profondeur comparait la profondeur actuelle à celle enregistrée : un mur fixe approché à 6 m/s à 30 images/s perdait 30 % de son historique par image, et 84 % à 30 m/s. La profondeur enregistrée est maintenant comparée à celle que la surface avait depuis la caméra précédente, sur CPU et sur GPU, pour les deux canaux et dans tous les modes. Une surface qui suit la caméra (cockpit, objet tenu) correspond toujours à sa profondeur actuelle : aucun pixel n’est rejeté plus qu’avant. Il faut pour cela les matrices de caméra : un hôte Vulkan doit lier `cameraParamsBuf` et activer `hasCameraMatrices`, y compris en mode 1, sinon l’ancien test s’applique. **Les résultats changent** quand la caméra se déplace le long de son axe ; `expectedPrevDepth` est nouvelle dans `math.hpp`.
- **O1, reprojection et prédiction dans un seul noyau.** Le GPU écrivait un enregistrement de 128 octets par pixel de sortie et par canal, puis le relisait. Les noyaux analytique, FP16, DP4a et CoopVec reprojettent maintenant leur propre pixel : 1012 Mio de moins de 1080p vers 4K (2375 à 1363 Mio), et la moitié de la mémoire de session en modes 2 et 3. La largeur du réseau (CoopVec) et le canal sont des constantes de spécialisation : un pipeline ne contient que ce qu’il exécute. Sur une RTX 3090, de 1080p vers 4K, l’image complète passe de 6,9 à 3,8 ms (CoopVec balanced), de 5,4 à 2,2 ms (CoopVec tiny), de 24,0 à 12,3 ms (FP16 balanced) et de 4,3 à 1,7 ms (analytique) ; la première création du pipeline CoopVec est 2 à 4 fois plus courte. Le backend CoopMat garde la passe séparée et son tampon. `VkPassTimings::reprojectMs` vaut 0 sauf avec CoopMat : `kpnPredictFilterMs` inclut la reprojection. Les résultats sont les mêmes aux arrondis près. Un noyau fusionné lie jusqu’à 28 tampons de stockage et 100 octets de push constants.
- **O2, une session n’alloue que ce que son mode utilise.** En mode 1, le tampon qui remplace les entrées optionnelles absentes, deux images A-Trous, les guides A-Trous et un tampon de travail à la taille de sortie disparaissent : 1363 à 825 Mio de 1080p vers 4K. En modes 2 et 3, le tampon de remplacement disparaît, et les images A-Trous aussi quand `enableATrous` est faux. `runFrameSync` et la session CPU n’allouent plus les tampons spéculaires en mode 1. Mêmes résultats.
- **A1, tests de robustesse temporelle** sur CPU et sur GPU : pixel invalide, ciel infini, déplacement avant et arrière, coupure de caméra avec et sans `resetHistory`, sur tous les backends. Aucun défaut trouvé lors d’une coupure.
- **B3, barrière entre deux images en modes 2 et 3.** Avec A-Trous, la première passe d’une image écrasait un tampon que la dernière passe de l’image précédente pouvait encore lire. Sur une Radeon intégrée, des images de 8x8 à 32x32 enregistrées à la suite étaient fausses à chaque essai ; les plus grandes et une RTX 3090 ne le montraient pas. `recordFrame` commence maintenant par une barrière de calcul dans ce cas : l’hôte n’en a pas besoin pour les tampons de la session.

## Limites

- Compilation depuis les sources ; cette publication ne fournit ni binaire applicatif précompilé ni téléchargement de modèle préentraîné.
- CyNKP exige CyNNL 0.4.x (validé avec le checkout local de développement à la révision `4b3812b8ad0faa3276dbea9f70422735d066866f`) ; CyNNL 0.3 et antérieur sont refusés à la configuration ou à la compilation. Compiler contre des sources CyNNL 0.4, pas contre une branche publiée plus ancienne.
- Le moteur Vulkan nécessite Vulkan 1.3, un compilateur Slang adapté et les capacités GPU du moteur sélectionné. Les vecteurs coopératifs dépendent du constructeur ; le moteur analytique ou un autre moteur neuronal compatible reste sélectionnable.
- La qualité sur scènes synthétiques et les temps propres à un matériel sont des exemples, sans garantie pour chaque moteur de rendu ou GPU. L’intégrateur doit entraîner sur des données représentatives.
- Une session exige une synchronisation externe. Les sessions CPU empruntent leur modèle. L’application hôte conserve la propriété du périphérique, de la file et des buffers Vulkan d’entrée/sortie.
- La transformation de Karis limite la luminance à environ 2000. CyNKP ne garantit ni conservation globale de l’énergie ni borne d’enveloppe convexe pour toute la chaîne temporelle avec accentuation.

Les problèmes se signalent dans le [suivi des tickets](https://github.com/MrMybal/CyNKP/issues). Ces notes décrivent les limites actuelles sans prétendre recenser chaque défaut.
