# CyNM 0.3.1

Distribution des sources. Compilez la bibliothèque et les outils en ligne de commande depuis le dépôt. Aucun statut stable/alpha/bêta ni aucune release applicative précompilée n’a été établi.

## Contenu

- Évaluation et distillation CPU ; inférence Vulkan et entraînement FP16 optionnels via CyNNL 0.4.2.
- Modes NeuralParametric et NeuralBrdf réciproque, trois profils, quatre références procédurales originales et repli analytique GGX.
- Sérialisation `.cynm` v1, échantillonnage cosinus/GGX exact, Slang inline et enregistrement direct/indirect par lots.
- Rendus comparatifs de sphères, benchmarks par timestamps et manuel anglais/français généré avec **CyDoc 0.2.0**.

## Changements de la 0.3.1

Corrections de l’audit du 22 décembre 2026. L’API ne fait que s’étendre et les fichiers `.cynm` existants se chargent comme avant. La peinture, le velours et le tissu donnent maintenant des fichiers plus gros par défaut (B1).

- **B1, les paillettes et les fils sont appris.** La grille avait 8 à 64 cellules par tuile, trop peu pour les paillettes de la peinture et les fils du tissu (48 et 64 par tuile) : le réseau apprenait leur moyenne, et le PSNR le cachait (tissu : 32 dB avec tous les fils perdus).
  - **La grille est réglable** : `BakeOptions::gridResolution` (`cynm-bake --grid N`), le nombre de cellules par tuile de son niveau le plus fin, un multiple de 8 entre 16 et 1024. Par défaut, chaque matériau demande la sienne avec `MaterialSource::gridResolution()` : 64 comme avant (`standardGridResolution`) pour le métal brossé et pour un matériau de l’hôte qui n’en dit rien, 256 (`fineGridResolution`) pour la peinture, le tissu et le velours. Comptez quatre cellules par répétition d’un motif ; deux ne suffisent pas.
  - **Le nombre de pas suit la grille** : `BakeOptions::steps` vaut maintenant 0 par défaut, soit 500 pas pour une grille de 64 comme avant et 8 000 pour 256, le même nombre d’échantillons par cellule. Avec 500 pas, une grille fine reste vide. Un nombre de pas donné explicitement est respecté : augmentez-le pour ces matériaux.
  - **Le détail perdu est mesuré** : `QualityReport::detail` est la part de la variation de la référence selon uv que le réseau restitue (1 = tout, 0 = rien ; un décalage constant ne compte pas), avec `detailSamples` (0 = pas mesuré). `cynm-bake` l’affiche et avertit en dessous de 0,5. Les deux sont enregistrés dans le fichier `.cynm` aux décalages 180 et 184, jusqu’ici du remplissage : le format reste en version 1 et les anciens fichiers se lisent comme non mesurés.
  - **Résultat**, options par défaut, Tiny, `NeuralBrdf` / `NeuralParametric` : détail de 0,89 / 0,87 pour la peinture, 0,93 / 0,88 pour le tissu, 0,91 / 0,94 pour le velours, contre environ 0 pour tous avant. **Recuisez ces matériaux pour obtenir leur motif.**
  - **Coût** de la grille fine : un fichier de 1,4 Mo au lieu de 0,1 Mo, et 2 Mo de mémoire GPU par matériau au lieu de 0,13 Mo (CyNNL garde les valeurs FP32 et FP16, entraînées et moyennées ; une évaluation en lit 340 Kio au lieu de 21). Une cuisson prend 6 à 13 s sur le CPU au lieu d’environ 1 s. Sur une RTX 3090, le temps d’évaluation est le même dans l’ordre de l’écran, et 1 à 1,1 fois plus long avec des uv aléatoires (1,4 au pire).
- **A1, cuire ses propres matériaux** (nouveau) : `distill`, `measureQuality` et `fitSamplingGuide` prennent une `MaterialSource`, une interface dont une seule fonction est à écrire, `evaluate(SurfaceSample)` : la BRDF. `evaluateParameters` (optionnelle) ouvre `NeuralParametric`, `envelope` (optionnelle) impose l’enveloppe de `NeuralBrdf`. Sans elles, le baker ajuste l’enveloppe (`fitEnvelope`) et le repli analytique sur la BRDF. `ReferenceMaterial` est maintenant une de ces sources : le code qui appelle `distill(ReferenceMaterial(...), ...)` compile sans changement. Un matériau qui renvoie une valeur non finie est refusé. Les cuissons des références en `NeuralBrdf` diffèrent dans les derniers bits (la cible est la BRDF divisée par son enveloppe, pour tous les matériaux) ; la qualité est la même.
- **B2, plus de couture entre les tuiles** : uv se répète mais la grille ne se répétait pas, donc les deux côtés d’une tuile n’avaient aucune raison de se raccorder : le métal brossé sautait de 0,2 au plus (sur une échelle de 0 à 1) à chaque répétition. La grille est maintenant périodique, sur le CPU et sur tous les chemins GPU. **CyNNL 0.4.2 est requis** (`EncodingConfig::periodic`). Les nouvelles cuissons ont la même taille et la même qualité, avec d’autres valeurs. Les fichiers `.cynm` existants se chargent et s’affichent comme avant, couture comprise : **recuisez-les pour la supprimer**. Un nouveau fichier est refusé par un CyNM construit sur CyNNL 0.4.1 ou plus ancien. Dans un shader hôte, prenez aussi les modules Slang de CyNNL 0.4.2.
- **B3, la documentation annonce la bonne version** : le README, les notes de conception et le manuel annonçaient 0.1.0, 0.2 ou 0.3.0. Le test `cynm-doc-versions` les compare maintenant à `CMakeLists.txt`.

## Changements de la 0.3.0

- CyNNL 0.4 (`4b3812b`) : `find_package(CyNNL 0.4)` ; le paquet CyNM est `find_package(CyNM 0.3)`.
- Plus d’envoi synchrone : `VkNeuralMaterial::create(ctx, asset, VkNeuralMaterialDesc)` n’enregistre et ne soumet rien, et `recordUpload(cmd, asset, staging)` enregistre les poids dans le command buffer de l’hôte depuis une `StagingRange` qui lui appartient (`uploadStagingBytes()`). `createAndUpload` garde la forme à une soumission pour les outils et les tests. **Changement d’API** : l’ancien `create(ctx, asset, queue, pool, ...)` disparaît ; `GpuTraining(ctx, queue)` ne prend plus de pool de commandes et déplace les poids avec les transferts `record…` de CyNNL.
- Évaluation inline par adresses de périphérique, pour le crochet `pathHookResolveMaterial` de Cyveyl : `VkNeuralMaterialDesc::deviceAddresses`, `inlineAddresses()` et `inlineMaterial()`, un enregistrement de 256 octets (`CynmInlineMaterial` en Slang) avec tout ce qu’il faut à un matériau.
- Une seule interface inline pour les deux chemins : `cynmEvalInline`, `cynmEvalMaterialInline` et `cynmParametersInline` ont la même signature dans `cynm` (FP16) et `cynm_coopvec` (CoopVec, avec repli FP16), avec `CynnlInlineAddresses` ou `CynnlInlineBuffers`. `cynmEvalInlineCoopVec<HidN>` lit par stockage générique. La convention du repère tangent est documentée, avec `cynmToTangent` / `cynmFromTangent`. Le module CoopVec instancie une forme par largeur de profil (16, 32, 64) ; `-DCYNM_COOPVEC_HIDDEN_WIDTH=<l>` n’en garde qu’une, car la création d’un pipeline CoopVec est lente avec les pilotes NVIDIA.
- SPIR-V depuis des fichiers ou fourni par l’hôte : les programmes de CyNM sont listés dans `src/vk/programs.inc` et `cynm::spirvPrograms()` ; `CYNM_EMBED_SPIRV=OFF` construit `cynm_vk` sans eux, et `cynm::SpirvLibrary` les fournit par `ExternalVkContext::shaderSource` à côté de ceux de CyNNL. `docs/BuildManifest.md` liste programmes, définitions, dépendances et conditions du moteur.
- Construction Cyngine : `CYNM_CYNGINE_STRICT`, `CYNM_CYNGINE_TIER` et `scripts/validate_cyngine.py` (chaîne d’outils du moteur, quatre paliers, `--wsl`). Les tests vérifient un exécuteur hôte (aucun thread de CyNNL), qu’il ne reste ni mémoire hôte de CyNNL ni allocation hôte Vulkan à la sortie, et repassent avec le chemin commun forcé et tous les programmes lus depuis des fichiers. Les outils demandent Vulkan 1.4 quand le chargeur l’offre.
- Problème connu : sous Mesa llvmpipe, l’évaluation inline par adresses de périphérique plante avec les réseaux de CyNM (chemin FP16 de CyNNL 0.4.0 ; correcte sur NVIDIA, buffers liés corrects sous llvmpipe). Le test Vulkan saute cette variante sur un périphérique logiciel (`CYNM_VK_INLINE_ADDRESSES_ON_CPU=1` la lance).

## Changements de la 0.2.0

- CyNNL 0.3 : le périphérique est créé à partir de `queryDeviceRequirements`, les kernels CyNM utilisent `ComputeKernel` et `cynnl_add_slang_shader`, le Slang inline suit `InlineEvalDescBuffer` et `inlineInferBindings`, et les compteurs indirects acceptent tout offset multiple de 4.
- `VkNeuralMaterial` exécute les kernels par lots de CyNNL puis une passe de décodage sur tous les backends (aussi rapide que la 0.1.0 ou plus sur tous les profils, jusqu’à 3,7×) ; `beginFrame` et `maxFramesInFlight` couvrent les hôtes sans push descriptors.
- Le baking GPU enregistre plusieurs pas par soumission et relit les pertes sans bloquer ; `skippedSteps()` indique les pas sautés par l’optimiseur.
- `cynmEvalInlineCoopVec<HidN>` évalue une seule largeur à vecteurs coopératifs dans les shaders hôtes. CMake 3.23 est requis ; `CYNM_FIND_CYNNL` consomme un CyNNL installé, et `CYNM_INSTALL` fournit alors `find_package(CyNM)`.
- Corrections : le poids diffus PBR est borné à zéro (la BRDF pouvait devenir négative avec metallic, clearcoat et sheen à 1) ; le PSNR du Mode 2 mesure la modulation avec un pic unitaire et ne dépend plus du nombre d’échantillons de validation ; `save` écrit un fichier temporaire puis le renomme ; `CpuNeuralMaterial` refuse les assets temporaires ; `--seed` accepte des valeurs 64 bits.
- L’entraînement et la validation retirent les échantillons du guide qui passent sous la surface. Bibliothèques statiques, macros Windows privées, CRC32 par table, tests de parité C++/Slang des helpers analytiques, builds AddressSanitizer/UBSan et libFuzzer, actions de CI épinglées par SHA.

## Limites de représentation et de plateformes

Le Mode 2 module une enveloppe analytique fixe et ne représente pas de BRDF arbitraires hors de cette enveloppe. Son estimateur de chemins est non biaisé pour sa BRDF représentée ; l’erreur d’approximation face à une source demeure. Les paramètres du Mode 1, dépendants de la vue, ne promettent pas la réciprocité. Les normales tangentes sont fournies pour l’intégration hôte ; l’évaluateur PBR intégré utilise la normale macroscopique.

Les références possèdent des contrats paramétriques et de BRDF réciproque distincts. Leurs graphes compacts ne démontrent pas d’avantage de vitesse neuronal. Le renderer d’exemple trace une sphère convexe vers un environnement HDR procédural, et non une scène générale à plusieurs objets. Aucun importeur général de graphes de matériaux ni chargeur de fichier HDR n’est fourni.

Medium garde 3×64 pour que les assets existants restent valides. L’entraînement GPU utilise FP16. L’inférence CPU est réentrante (depuis CyNNL 0.3) et alloue sa mémoire temporaire à chaque appel. Les ressources Vulkan et leur contexte doivent vivre jusqu’à la fin des commandes soumises.

Le développement local a couvert Windows x64 et une RTX 3090. Linux, ARM64, AMD et Lavapipe demandent une validation sur cible ; la configuration de CI ne garantit pas la compatibilité. Les fichiers visent des pipelines d’assets de confiance ; CRC32 détecte la corruption, sans authentifier les données.

## Problèmes et dépendances

Signalez les problèmes reproductibles dans le [suivi des problèmes](https://github.com/MrMybal/CyNM/issues). Aucune liste de correctifs par ticket n’est publiée. Consultez le manuel pour le dépannage et le README pour le périmètre des dépendances et licences. La version de CyDoc est indépendante de celle de CyNM.
