# CyNRC 0.2.0 → CyNNL 0.4.0 : rapport de migration (partie B du handoff)

Réponse à `Cyngine/Engine/docs/libraries/handoff/NeuralLibraries-CyNNL04.md`, partie B, pour
CyNRC. Référence : CyNNL 0.4.0, commit `4b3812b` (non modifié). Machine : NVIDIA GeForce RTX 3090
(Windows 10), WSL Ubuntu 24.04 (llvmpipe).

## 1. Ce que demandait le handoff, et où c’est

| Demande | Fait | Où |
|---|---|---|
| Accepter CyNNL 0.4 | `find_package(CyNNL 0.4)`, contrôle de version ≥ 0.4.0 en mode `add_subdirectory` | `cmake/ImportCyNNL.cmake` |
| SPIR-V lu depuis un dossier ou fourni par l’hôte | `CYNRC_EMBED_SPIRV=OFF`, `cynrc::vk::SpirvLibrary` (`IShaderBinarySource`), `VkNrcCreateInfo::shaderSource`, puis `ExternalVkContext::shaderSource`, puis la copie embarquée ; liste dans `src/vk/programs.inc` et dans le manifeste | `include/cynrc/vk/shader_source.hpp`, `src/vk/shader_source.cpp`, `docs/BuildManifest.md` |
| Formes `record…` | `recordUploadFromCpu`, `recordDownloadToCpu` + `applyDownloadToCpu`, `recordResetCache`, `recordTrainStateReadback`, zones `StagingRange` de l’hôte ; les formes synchrones restent pour les outils | `include/cynrc/vk/session.hpp` |
| Évaluation en ligne par adresses, même interface `…` / `…_coopvec` | `cynrcEvalInline(…, space, desc, network)` dans `cynrc` et `cynrc_coopvec`, sur `CynnlInlineBuffers` ou `CynnlInlineAddresses` ; `VkNrcCreateInfo::deviceAddressBuffers` ; bloc `NrcDeviceData` (336 octets) écrit par `recordBeginFrame`, adresse `deviceDataAddress()` ; fonctions `cynrcLoadDeviceData`, `cynrcAppendQueryAt`, `cynrcReserveTrainVerticesAt`, `cynrcWriteTrainVertexAt`, `cynrcAppendTrainRecordAt` | `shaders/public/cynrc.slang`, `shaders/public/cynrc_coopvec.slang` |
| Déterminisme | `setWeightsFrozen` (`recordTrain` n’enregistre plus que ses horodatages) ; `recordResetCache(cmd, staging, seed)` ; `deterministicTraining` → `VkNetworkCreateInfo::deterministicReductions` | `session.hpp`, `session_vk.cpp` |
| Mémoire | `Impl` de la session et de `SpirvLibrary` via `cynnl::HostAllocated` / `cynnl::Vector` ; objets Vulkan par CyNNL (`allocationCallbacks`) ; `allocatedDeviceMemoryBytes()` ; rien de gardé à l’arrêt (vérifié par un test) | `session_vk.cpp`, `shader_source.cpp`, `tests/vulkan/test_cynnl04.cpp` |
| Un seul `VkContext` | `VkNrcSession::create` prend celui de l’hôte ; les tests dérivent leur contexte d’un `ExternalVkContext` comme le moteur | `tests/vulkan/vk_test_harness.cpp` |
| CyNRC : tampons de requêtes avec adresses | requêtes, enregistrements, sommets et leurs compteurs avec `SHADER_DEVICE_ADDRESS` quand demandé | `session_vk.cpp` |
| CyNRC : `resetCache` non synchrone | `recordResetCache` | idem |
| CyNRC : gel des poids | `setWeightsFrozen` / `weightsFrozen` | idem |
| CyNRC : unités | documentées : un même repère et une même unité pour positions et boîte de la scène ; Cyveyl donne la boîte relative à la caméra, en centimètres, à chaque image | en-tête de `session.hpp`, `cynrc.slang`, manuel (`integration#units`), manifeste |

## 2. Ce qui a changé de nature

### Fichiers

- **Nouveaux :** `include/cynrc/vk/shader_source.hpp`, `src/vk/shader_source.cpp`,
  `src/vk/programs.inc`, `src/vk/cornell_programs.inc`, `shaders/kernels/inline_eval.slang`,
  `cmake/Deps.cmake`, `third_party/` (doctest 2.4.11 et sa licence), `docs/BuildManifest.md` (+ `.fr`),
  `scripts/validate_cyngine.py`, `tests/vulkan/test_cynnl04.cpp`,
  `tests/vulkan/shaders/device_data_eval.slang`.
- **Supprimés :** `cmake/FetchDeps.cmake` (plus aucun téléchargement à la configuration),
  `shaders/kernels/inline_eval_fp16.slang` et `inline_eval_coopvec.slang` (remplacés par une seule
  source, `inline_eval.slang`).
- **Cibles :** le rendu Cornell Box quitte `cynrc_core` / `cynrc_vk` pour `cynrc_cornell` et
  `cynrc_cornell_vk` (tests, mesures, images de la documentation). Le moteur ne livre que
  `cynrc_core` + `cynrc_vk`.
- **API C++ :** ajouts seulement (rien de retiré ni de renommé), sauf la disposition des liaisons du
  noyau interne `recordInlineEval` (11 au lieu de 8 / 9), qui n’est pas une API publique.
- **Version :** CyNRC 0.2.0.

### Programmes de shader

- Tous renommés avec le préfixe `cynrc_` (une même source de SPIR-V peut servir CyNNL et CyNRC).
- Le noyau inline : une source, deux programmes (`cynrc_inline_eval`, `cynrc_inline_eval_coopvec`),
  11 liaisons (requêtes, descripteur, les 8 champs de `CynnlInlineBuffers`, sortie) et le même appel
  `cynrcEvalInline`. `cynrc_inline_eval_coopvec` fait 7,3 Mo de SPIR-V (7,0 Mo avant).
- Modules publics : `NrcDeviceData` et les fonctions `…At` dans `cynrc` ; surcharges non génériques
  de `cynrcEvalInline` dans `cynrc_coopvec`. `cynrcEvalInlineFp16` et `cynrcEvalInlineCoopVec`
  restent.
- Deux programmes de test (FP16 et CoopVec construit comme `CYVEYL_COOPVEC` de Cyveyl :
  `spirv_1_6`, `-fvk-use-scalar-layout`) qui n’atteignent CyNRC que par l’adresse du bloc.

### Dépendances

- CyNNL ≥ 0.4.0 (au lieu de 0.3.0). doctest copié dans `third_party/` (au lieu de FetchContent).
- slangc 2026.23.1 épinglé (par `CYNNL_SLANGC_PATH`).

### Résultats numériques

- Processeur : inchangés (12 cas, 1910 assertions, mêmes seuils).
- GPU : mêmes seuils de parité qu’avant ; nouvelles égalités exactes : forme enregistrée = forme
  synchrone (téléversement, téléchargement, remise à zéro : écart 0) ; inline par adresses =
  `recordInlineEval` (écart 0 en FP16 et en CoopVec) ; poids gelés : sorties identiques au bit près
  sur trois images d’entraînement. Écarts mesurés (RTX 3090) :

| Mesure | Chemin par défaut | Chemin commun forcé |
|---|---|---|
| Moteurs CyNNL (inférence / entraînement) | coopvec / coopmat | fp16 / fp16 |
| Mode 1, parité CPU (préréglages 0 / 1 / 2) | 1,47e-3 / 1,35e-3 / 4,47e-4 | 6,90e-4 / 5,40e-4 / 2,86e-4 |
| Mode 2 inline FP16 vs CPU | 1,23e-4 | 1,23e-4 |
| Mode 2 inline CoopVec vs CPU | 6,79e-4 | — (désactivé) |
| Inline par adresses CoopVec vs FP16 | 5,39e-4 | — |
| Mode 3 GI raster pleine résolution vs CPU | 5,37e-4 | 7,99e-5 |

## 3. Tests

Outils du moteur : Clang 23.1.7, CMake 4.5.1, Ninja 1.13.2, slangc 2026.23.1, avec le fichier de
chaîne et les options du moteur (`scripts/validate_cyngine.py`). Chaque palier lance trois entrées
CTest : `cynrc-tests-cpu` (12 cas), `cynrc-tests-vulkan` (16 cas) et
`cynrc-tests-vulkan-addresses` (1 cas). Les deux entrées Vulkan tournent deux fois : comme le
périphérique le permet, puis sur le chemin commun forcé (`CYNRC_VK_FORCE_COMMON=1`).

| Palier | Windows (RTX 3090) | Linux (WSL, llvmpipe) |
|---|---|---|
| Debug | passe, deux chemins | passe, deux chemins |
| Development | passe, deux chemins | passe, deux chemins |
| Test | passe, deux chemins | passe, deux chemins |
| Shipping | bibliothèques et `cynrc-tests-cpu.exe` construits ; édition de liens ThinLTO des exécutables Vulkan non terminée (voir ci-dessous) | passe, deux chemins (ThinLTO, construction en 11 min) |
| Development, `CYNRC_EMBED_SPIRV=OFF` | passe, deux chemins (programmes lus depuis le dossier) | — |

Avec MSVC (presets du dépôt) : `cpu-release` et `cpu-asan` passent ; `vk-release` passe sur les
deux chemins, et avec les programmes lus depuis le dossier (`CYNRC_VK_SPIRV_FROM_DIR=1`).

**Shipping Windows.** Les exécutables qui lient `cynnl_vk` (SPIR-V embarqué, 16 Mo) restent en
édition de liens ThinLTO : après 1 h 34, chaque `lld-link` occupe un cœur à 100 % avec une mémoire
constante. Douze autres `lld-link` étaient dans le même état au même moment, pour cynpg, cyntc,
cy3dgne et cynm. Le même palier passe sous Linux (`ld.lld`, ThinLTO) : le défaut vient de
`lld-link` (ThinLTO COFF) sur ces liens, pas de CyNRC. J’ai arrêté les deux éditions de liens
CyNRC. À vérifier côté moteur : une édition de liens Shipping Windows d’un exécutable qui lie
`cynnl_vk`.

## 4. Remarques pour le moteur

- **Compilation à froid du pipeline CoopVec.** Avec un cache du pilote vide, le pilote NVIDIA a mis
  431 s et jusqu’à 12,7 Go de mémoire pour construire le pipeline du programme de test CoopVec
  (7,4 Mo de SPIR-V) ; ensuite, cache chaud, toute la suite Vulkan tourne en moins d’une minute.
  Donner un `pipelineCache` conservé entre deux exécutions et créer les sessions au chargement.
- **Alignement de `NrcDeviceData`.** `NrcSpaceParams` est aligné sur 16 octets côté C++ ; le bloc
  fait donc 336 octets (8 octets réservés à la fin), identique en disposition scalaire et std430.
- **Linux (WSL).** Le seul périphérique Vulkan est llvmpipe : pas de CoopVec ni de CoopMat, donc
  les deux exécutions de la suite Vulkan y passent par le chemin commun.
- **llvmpipe et le chemin par adresses.** Sous llvmpipe (Mesa 25.2.8, LLVM 20.1.2), le noyau de test
  qui lit le réseau par `NrcDeviceData` plante (SIGSEGV dans le code compilé par llvmpipe) quand
  il suit un cas Cornell dans le même processus. Seul, ou après les autres cas CyNNL 0.4, il passe
  avec un écart nul. Ce qui a été vérifié au moment du plantage :
  - le bloc lu par le noyau est identique, octet pour octet, à celui de l’hôte ;
  - la table des couches et le nombre de couches sont justes ;
  - le SPIR-V est valide (`spirv-val`) ;
  - un tas empoisonné (`MALLOC_PERTURB_`, seuil `mmap` relevé) ne le fait pas planter ;
  - ni un seul fil (`LP_NUM_THREADS`), ni l’optimiseur coupé (`GALLIVM_PERF=no_opt`), ni des
    vecteurs de 128 bits n’y changent rien.

  L’indice fautif est une valeur flottante restée dans la pile du code compilé, ce qui désigne un
  état gardé par llvmpipe d’un noyau à l’autre. Le cas tourne donc dans un processus à lui
  (entrée CTest `cynrc-tests-vulkan-addresses`), partout. CyNNL teste ce chemin avec des adresses
  en constantes poussées ; un hôte qui lit le bloc par pointeur sous llvmpipe peut rencontrer le
  même défaut. Aucun écart sur NVIDIA.
