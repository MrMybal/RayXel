# CyNPG 0.2.0

Distribution des sources. Aucun statut stable, alpha ou bêta n’a été établi.

## Fonctionnalités incluses

- Guidage CPU C++20 avec mélanges vMF sphériques et MIS défensif à un échantillon.
- Entraînement KL pondéré par l’API en deux temps de CyNNL 0.4 (dL/dSortie externe), Adam et EMA.
- Enregistrement Vulkan 1.3 direct/indirect sans possession du périphérique, sur le
  `cynnl::vk::VkContext` partagé de l’hôte.
- Formes `record…` de tous les transferts (`recordInitialize`, `recordReset`,
  `recordUploadFromCpu`, `recordDownloadToCpu` + `applyDownloadToCpu`,
  `recordTrainStateReadback`) : rien n’est soumis ni attendu pendant une image. Poids gelés
  (`setWeightsFrozen`) et remise à l’état initial d’une graine.
- Requêtes de guidage inline avec une seule interface pour les deux chemins : `cynpg` (FP16) et
  `cynpg_coopvec` (vecteurs coopératifs quand le réseau tourne en CoopVec), par tampons liés
  (`InlineBindings`) ou par une seule adresse de périphérique (`InlineGuide`, `cynpgGuideInline`).
- Programmes de calcul listés dans `src/vk/programs.inc` ; `CYNPG_EMBED_SPIRV=OFF` et
  `cynpg::vk::SpirvLibrary` pour un hôte qui compile ou livre lui-même le SPIR-V.
- Conditions de construction de Cyngine : `CYNPG_CYNGINE_STRICT`, `CYNPG_CYNGINE_TIER`,
  `scripts/validate_cyngine.py`, [manifeste de construction](docs/BuildManifest.md).
- Presets Lite, Balanced et Ultra, capacités distinctes pour inférence et entraînement.
- Scène indirecte à deux pièces, ouverture mobile, exports PPM et timestamps GPU.
- Paquet CMake installable : `find_package(CyNPG 0.2)` -> `cynpg::core`, `cynpg::vk`, modules Slang
  publics, SPIR-V compilé (`CYNPG_SPIRV_DIR`).
- Manuel hors ligne anglais/français généré avec CyDoc 0.2.0.

## Changements depuis 0.2.0

- **O1.** Un appel indirect (`recordQueryGuideIndirect`, `recordTrainStep` avec un compteur GPU)
  lance ses propres passes par `vkCmdDispatchIndirect`, à la taille du compteur et non de la
  capacité : 194 invocations de shader au lieu de 131 137 pour 17 requêtes dans une capacité de
  65 536. Mêmes résultats. Un programme requis de plus, `cynpg_indirect_dispatch` : un hôte qui livre
  lui-même le SPIR-V doit l’ajouter.
- **O2.** Nouveau `VkNpgCreateInfo::batchedQueries` (`true` par défaut, sans changement). `false`,
  pour un hôte qui n’évalue le guide que dans ses propres shaders, n’alloue aucun tampon de requêtes
  par lots : 35 Mo de mémoire du périphérique au lieu de 194 Mo pour la configuration par défaut.
  `recordQueryGuide*` est alors refusé ; l’entraînement et les requêtes inline ne changent pas.
- **A1. Les résultats de l’entraînement changent.** Les poids d’entraînement (luminance / pdf) sont
  divisés par leur moyenne glissante avant la borne `maxTrainingWeight`. En 0.2, une scène en unités
  physiques amenait presque tous les poids sur la borne et le guide n’apprenait rien ; les mêmes
  échantillons donnent maintenant le même guide quelle que soit l’exposition. `maxTrainingWeight`
  devient un contraste : 100 vaut cent fois l’observation moyenne. Nouveaux
  `NpgConfig::normalizeTrainingWeight` (`true` par défaut ; `false` redonne les poids de 0.2) et
  `trainingWeightDecay` (0.9 par pas), `TrainStats::weightScale`, `VkNpgSession::weightMeanBuffer()`,
  `importanceWeight()`, un paramètre `mean` (1 par défaut) à `trainingWeight()` /
  `cynpgTrainingWeight()`, et `cynpgImportanceWeight()` / `cynpgNormalizedWeight()` en Slang.
  `TrainStats::meanKl` et `meanWeight` utilisent les nouveaux poids. Deux programmes requis de plus,
  `cynpg_weight_sums` et `cynpg_weight_mean`.
- **A5. Demande CyNNL 0.4.2.** CyNPG importe CyNNL par le module que CyNNL partage
  (`cynnl_import()`) : plusieurs librairies de la famille tiennent dans un même build. Un CyNNL déjà
  présent est vérifié puis réutilisé, et les options `CYNNL_*` du cache de l’application ne sont plus
  écrasées. Les sources de CyNNL se construisent maintenant dans `_cynnl/` au lieu de `cynnl/`.
  `cynpg::vk::SpirvLibrary` garde son interface au-dessus de la classe de CyNNL : `loadDirectory`
  échoue maintenant sur un fichier `.spv` présent mais illisible (0.2 le comptait comme absent), et
  ses copies n’utilisent plus l’allocateur hôte.
- **B1.** La scène de la porte (tests et benchmark) pondère la lumière avec le même alpha borné que
  l’échantillonnage. Seul son rendu GPU guidé à chaque rebond, avec un alpha hors de [0.25, 0.75],
  était biaisé ; le benchmark refusait déjà une telle valeur et le dit maintenant avant de créer le
  périphérique.

## Changements depuis 0.1.0

- Demande CyNNL 0.4 (`find_package(CyNNL 0.4)`, vérification de `CYNNL_VERSION` à la compilation).
- `InlineBindings` gagne les tampons CoopVec et `coopVecReady` ; toutes ses tranches sont valides
  (des tampons de remplacement pour ceux qu’un réseau n’a pas). `cynpgQueryInlineFp16` reste.
- `VkNpgCreateInfo` gagne `deviceAddressBuffers` et `shaderSource`.
- La mémoire CPU durable passe par l’allocateur hôte de CyNNL ; rien n’est gardé à l’arrêt.
- Les programmes GPU de la scène de la porte sont des programmes de test et de banc, lus depuis un
  dossier.
- Les résultats numériques ne changent pas : mêmes programmes, même réseau initial pour une graine.

## Dépendances et limites

La dépendance neuronale est CyNNL 0.4 (0.4.2 ou plus) ; sa version est indépendante de CyNPG 0.2.0.
L’inférence CoopVec accepte jusqu’à 64 sorties : les 32/48 sorties de CyNPG peuvent utiliser
CoopVec. Inspectez le backend actif.

Le FP16 inline consomme beaucoup de registres/pile par rayon. Les fortes charges d’un GPU intégré
peuvent dépasser le budget temps réel. Un shader qui importe `cynpg_coopvec` pèse environ 7 Mo de
SPIR-V et met plusieurs minutes à compiler quand le pilote ne l’a pas en cache : gardez un cache de
pipelines. Les presets actuels guident la radiance ; la rugosité reste réservée. Un pas
d’entraînement de compte nul ou non fini est sauté sur GPU.

Windows x64 (NVIDIA) et Linux x64 (WSL, Lavapipe) sont les plateformes exercées localement ; ARM64
demande une validation sur cible. Aucun binaire n’est distribué.

[Suivi des problèmes](https://github.com/MrMybal/CyNPG/issues) ·
[Manuel](Documentation/Documentation.html#/fr/overview)
