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

La dépendance neuronale est CyNNL 0.4 ; sa version est indépendante de CyNPG 0.2.0.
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
