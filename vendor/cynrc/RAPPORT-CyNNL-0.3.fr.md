# CyNRC → CyNNL 0.3.0 : rapport d'intégration

Référence examinée lors de l’intégration : CyNNL 0.3.0, commit `4820880` (non modifié).
Machine de test : NVIDIA GeForce RTX 3090, MSVC 2022, Ninja, slangc 2026.23 (fourni par CyNNL).

## 1. Problèmes CyNNL

### 1.1 [Bloquant] Les modules CMake de CyNNL sont masqués par ceux du projet parent

- **Fichiers :** `CMakeLists.txt:35-40` (`list(APPEND CMAKE_MODULE_PATH …)` puis `include(FetchDeps)` et `include(SlangCompile)`) et `src/vk/CMakeLists.txt:1`.
- **Problème :** en mode `add_subdirectory`, `CMAKE_MODULE_PATH` est hérité du parent. CyNNL ajoute son dossier `cmake/` **à la fin** de la liste. Si le parent a un module du même nom, `include(FetchDeps)` charge donc celui du parent.
- **Symptôme :** `Target "cynnl_vk" links to: cynnl::volk but the target was not found` (`src/vk/CMakeLists.txt:459`).
- **Reproduction minimale :**
  ```cmake
  # parent/CMakeLists.txt, avec parent/cmake/FetchDeps.cmake (n'importe quel contenu)
  cmake_minimum_required(VERSION 3.23)
  project(P CXX)
  list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
  add_subdirectory(../CyNNL _cynnl)   # CYNNL_ENABLE_VULKAN=ON
  ```
- **Correctif suggéré :** `include("${CMAKE_CURRENT_LIST_DIR}/cmake/FetchDeps.cmake")`, ainsi que pour SlangCompile, ou `list(PREPEND …)`.
- **Contournement dans CyNRC :** les modules CyNRC sont inclus par leur chemin complet et CyNRC n'ajoute plus rien à `CMAKE_MODULE_PATH`.

### 1.2 [Bloquant pour CoopVec inline] `cynnl_inline_eval_coopvec` ne ré-exporte pas `CynnlCoopLayerMeta`

- **Fichier :** `shaders/public/cynnl_inline_eval_coopvec.slang:13` (`import cynnl_coopvec;`, non `__exported`).
- **Problème :** la signature publique de `cynnlEvalInlineCoopVec` utilise `StructuredBuffer<CynnlCoopLayerMeta>`, or ce type n'est pas visible avec les imports documentés : en-tête du module et `docs/inline-eval.fr.md` (tableau des évaluateurs), qui indiquent `import cynnl; import cynnl_inline_eval_coopvec;`.
- **Reproduction minimale :**
  ```hlsl
  import cynnl;
  import cynnl_inline_eval_coopvec;
  StructuredBuffer<CynnlCoopLayerMeta> gCoopLayers;   // error[E30015]: undefined identifier 'CynnlCoopLayerMeta'
  ```
  Compilé avec `-capability spvCooperativeVectorNV -profile spirv_1_6`.
- **Correctif suggéré :** `__exported import cynnl_coopvec;` dans le module, ou ajouter `import cynnl_coopvec;` à la documentation.
- **Contournement dans CyNRC :** `shaders/public/cynrc_coopvec.slang` fait `__exported import cynnl_coopvec;`.

### 1.3 [Moyen] `VkNetwork::recordInferIndirect` tronque silencieusement

- **Fichier :** `src/vk/network_vk.cpp:2113` (`capped = std::min(maxSamples, maxInferBatchSize)`, plus la capacité scratch en mode non fusionné).
- **Problème :** au-delà de `maxInferBatchSize`, les échantillons ne sont jamais évalués. Pourtant :
  - le `Status` renvoyé est `ok` ;
  - aucun commentaire de `include/cynnl/vk/network.hpp:151` ne le signale ;
  - `recordInfer` (direct), lui, découpe en blocs.
- **Ambiguïté de doc :** la note CyNRC de `docs/migration-0.3.fr.md`, « passez directement les grands compteurs indirects », se lit comme « plus de limite », alors qu'elle concerne seulement le repliement des groupes de travail.
- **Reproduction minimale :**
  1. `maxInferBatchSize = 1024`.
  2. `recordInferIndirect(cmd, in, out, count, /*maxSamples=*/4096)` avec `count[0] = 4096`.
  3. Résultat : `Status` ok, mais `out[1024..4095]` n'est pas écrit.
- **Correctif suggéré :** renvoyer `InvalidArgument` si `maxSamples > maxInferBatchSize`, découper en blocs (comme `recordInfer`), ou documenter le plafonnement.
- **Impact sur CyNRC aujourd'hui :** aucun. `VkNrcSession` fixe `maxInferBatchSize = max(maxQueries, maxRasterPixels, maxTrainRecords)` et l'inférence fusionnée rend cette limite gratuite.

### 1.4 [Moyen] `cynnl::vk_headless` n'est ni installé ni exporté

- **Fichier :** `CMakeLists.txt:214-217`. `_cynnl_install_targets` contient `cynnl_vk`, `cynnl_volk` et `cynnl_vulkan_headers`, mais pas `cynnl_vk_headless`. `cmake/CyNNLConfig.cmake.in` ne le mentionne pas non plus.
- **Problème :** un consommateur `find_package(CyNNL)` n'a pas `HeadlessHost`, alors que `VERSION.fr.md` le présente comme une bibliothèque d'aide optionnelle pour les tests et la CI des consommateurs.
- **Reproduction minimale :** `cmake --install` de CyNNL, puis dans un projet `find_package(CyNNL 0.3 CONFIG REQUIRED)` : `if(TARGET cynnl::vk_headless)` est faux.
- **Contournement dans CyNRC :** avec `CYNRC_USE_INSTALLED_CYNNL=ON`, les tests Vulkan et le bench sont désactivés et un message STATUS l'indique.

### 1.5 [Faible] `submitOneShot` ne peut pas annuler une soumission

- **Fichier :** `include/cynnl/vk/buffer.hpp:89` : `submitOneShot(ctx, queue, pool, const std::function<void(VkCommandBuffer)>&)`.
- **Problème :** les `record*` renvoient un `[[nodiscard]] Status` et la doc dit de ne pas soumettre un tampon dont l'enregistrement a échoué. Mais l'assistant, qui prend un callback `void`, soumet toujours ce tampon.
- **Correctif suggéré :** une surcharge `std::function<Status(VkCommandBuffer)>` qui saute la soumission et renvoie l'erreur.
- **Contournement dans CyNRC :** `VkTestHarness::recordAndSubmit` renvoie l'erreur d'enregistrement en priorité. Le tampon partiel reste soumis, ce qui n'est acceptable que pour les tests.

### 1.6 [Remarque] `VkNetwork::reinitialize` passe par le CPU

- **Fichier :** `src/vk/network_vk.cpp:2613-2620`. La fonction appelle `CpuNetwork::create(cfg)` puis `uploadFromCpu`, de façon synchrone.
- **Statut :** conforme à la doc (« Synchronous ») et le résultat est exact. Le test ajouté le confirme : parité exacte avec `CpuNrcSession::create` au même seed, EMA = maître.
- **Limite :** ce n'est pas une réinitialisation GPU. Le coût est hôte plus transfert de tous les paramètres, donc inutilisable en cours d'image.

### 1.7 [Faible] Compteur de pas GPU sur 32 bits

- **Problème :** le mot `CYNNL_TRAIN_STATE_MLP_STEP` (3) de `trainStateBuffer` est un `uint` 32 bits, alors que `VkNetwork::TrainState::mlpStep` est un `uint64_t`.
- **Impact :** le compteur reboucle après 2³² pas, soit environ 207 jours à 4 pas par image et 60 i/s. Cela touche aussi le seuil d'amorçage `bootstrapMinTrainSteps`, évalué sur GPU dans CyNRC.
- **Suggestion :** documenter la largeur, ou exposer deux mots.

### 1.8 [Action] CI GitHub

La CI de CyNRC clone `CyNNL` depuis GitHub, où la 0.3.0 n'est pas poussée. Tant que ce n'est pas fait, la configuration échoue avec ce message clair : `CyNNL >= 0.3.0 is required`.

## 2. Contournements CyNRC remplacés par l'API officielle

| Avant (CyNRC) | Après (CyNNL 0.3) |
| --- | --- |
| `cmake/SlangCompile.cmake`, `cmake/EmbedSpv.cmake` | `cynnl_add_slang_shader(... NAMESPACE cynrc::shaders)` et `CYNNL_SLANG_INCLUDE_DIRS` |
| Shader `prepare_train_batch.slang` (mini-lot GPU maison) | `cynnl::vk::GatherKernel`, même règle que `CpuNetwork::trainStepGather` |
| Mini-lot CPU à `wangHash` | `CpuNetwork::trainStepGather` (graine `frameIndex << 32 \| step`, CPU et GPU identiques) |
| Inférence découpée (`maxInferChunkSize`, `mainBuildChunkCount`) | Inférence fusionnée, `maxInferBatchSize` séparé de `maxTrainBatchSize` |
| `dampInitialOutputLayer` | `MlpConfig::outputLayerInitScale` (`kNrcOutputLayerInitScale = 0.05`) |
| Compteur d'étapes côté hôte (`totalTrainSteps_`) | État d'entraînement CyNNL. Le seuil d'amorçage est lu sur GPU (`trainStateBuffer`) ; ajout de `readTotalTrainSteps` et `readTrainState` |
| `syncInlineWeights` (aller-retour CPU, instantané) | Tampons vivants : `inlineInferBindings`, `InlineEvalDescBuffer`, `cynnlEvalInlineFp16` / `cynnlEvalInlineCoopVec` |
| Pipelines et descripteurs maison (`PipelineObj`, anneau de descripteurs) | `ComputeKernel`, avec push descriptors ou `DescriptorArena` |
| Création d'instance et de périphérique du harnais de test (~250 lignes) | `cynnl::vk::HeadlessHost` (`queryDeviceRequirements`, `enabledFeatureChain`, `CYNNL_VK_*`) |
| `resetCache` GPU recréé à la main | `VkNetwork::reinitialize` |
| `record*` renvoyant `void` | `record*` renvoyant un `Status`, propagé dans la session, le renderer Cornell, les tests et le bench |
| — | Nouveaux réglages : `recordLossReadback` (non bloquant), `beginFrame(slot)`, `maxFramesInFlight`, `pipelineCache` |

## 3. Tests

| Configuration | Résultat |
| --- | --- |
| `cpu-release` (Vulkan désactivé) | 10/10 cas, 289 assertions, aucun avertissement /W4 |
| `vk-release`, tests CPU | 10/10 cas, 289 assertions |
| `vk-release`, tests Vulkan, toutes fonctions | 10/10 cas, 20 589 assertions |
| `vk-release`, `CYNNL_VK_DISABLE=push,coopvec,coopmat` | 10/10 cas, 20 202 assertions (DescriptorArena et FP16) |
| `CYNNL_VK_VALIDATION=1` | **Non exécuté** : `VK_LAYER_KHRONOS_validation` n'est pas installée sur la machine |
| `cynrc-bench` complet | OK, environ 9,5 min. Modes 1 et 3 en 1080p et 1440p, entraînement 1/2/4 pas, qualité Cornell 512² cohérente avec les tests |

Tests ajoutés :

- `resetCache` GPU = session CPU neuve, même graine (`outputLayerInitScale`, EMA = maître) ;
- `recordTrain` sans échantillons : compteur d'étapes inchangé.

Le test de parité gather/entraînement CPU contre GPU n'a pas été écrit.
