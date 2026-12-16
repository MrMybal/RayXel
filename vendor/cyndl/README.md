# CyNDL — Cy Neural Deferred Lighting

**Version 0.3.0** · [Réglage RayXel pour les reflets](../../mods/CyNDL-Reflets.rxmod) · [Essai V/R sur caméra mobile](docs/reflets.md).

Le profil classique produit deux triplets HDR. Les profils OnlineLive `quality` et `split` ajoutent la transmission, avec un réseau à neuf sorties ou deux réseaux à trois et six sorties. Le réglage CyNDL-Reflets choisit Split à 8 192 chemins par image. Le modèle figé ne lance aucun rayon d’éclairage. La visibilité primaire reste à la charge de RayXel.

Le mode **OnlineLive** actualise le réseau avec des échantillons de l’hôte. Le mode **BakedConditioned** reçoit aussi la direction du soleil, l’heure et quatre intensités de lampe. Les deux modes partagent le code et la tête à six canaux. Leurs dimensions d’entrée diffèrent, donc leurs poids ne sont pas interchangeables.

## Construire

Utiliser CMake 3.23+, un compilateur C++20 et les sources de CyNNL 0.4.0 dans `../CyNNL`. Les commandes suivantes utilisent Ninja depuis un terminal de développement. Le cœur ne dépend que de `cynnl::core`.

```sh
cmake -S . -B build/cpu-ci -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNDL_ENABLE_VULKAN=OFF -DCYNNL_DIR=../CyNNL
cmake --build build/cpu-ci
ctest --test-dir build/cpu-ci --output-on-failure
build/cpu-ci/cyndl-bake --backend cpu --preset lite --steps 220 --batch 512 --output lite.cyndl
```

Vulkan 1.3 ou 1.4 utilise les en-têtes et le chargeur volk fournis par CyNNL. Placer Slang 2026.23.1 dans le PATH ou fournir `-DCYNNL_SLANGC_PATH=/chemin/vers/slangc`. Les passes CyNDL utilisent SPIR-V 1.6, `-fvk-use-scalar-layout` et `-fvk-use-entrypoint-name`.

```sh
cmake -S . -B build/gpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNDL_ENABLE_VULKAN=ON
cmake --build build/gpu
ctest --test-dir build/gpu --output-on-failure
build/gpu/cyndl-tests-vulkan 3090
build/gpu/cyndl-tests-vulkan Radeon
build/gpu/cyndl-bake --backend gpu --device 3090 --preset balanced --steps 2048 --batch 4096 --spp 2 --output scene.cyndl
build/gpu/cyndl-bench --device 3090 --frames 21 --dump-images results/final --steps 8192
build/gpu/cyndl-bench --device Radeon --frames 9
build/gpu/cyndl-bench --compare-pt --device 3090 --frames 61 --model results/final/balanced.cyndl
build/gpu/cyndl-bench --compare-pt --device Radeon --frames 9 --model results/final/balanced.cyndl
```

Le nom du périphérique est un filtre de sous-chaîne. Effacer `CYNNL_VK_DEVICE` si la variable de l’hôte masque ce filtre. Les outils headless attendent chaque soumission. La création à froid des pipelines par les pilotes peut prendre plusieurs minutes et beaucoup de mémoire hôte. Conserver les sessions et fournir un `VkPipelineCache` dans le moteur.

Avec `-DCYNDL_EMBED_SPIRV=OFF`, les fichiers CyNDL se trouvent sous `build/gpu/spirv`. `VkOptions::shaderDirectory` choisit un autre chemin. La source `ExternalVkContext::shaderSource` peut aussi répondre aux noms des passes sans suffixe. Les outils chargent les programmes CyNNL via `cynnl::vk::SpirvLibrary` depuis `CYNNL_SPIRV_DIR` ou le répertoire de compilation de CyNNL. Cette bibliothèque ne référence que les noms internes de CyNNL. Une installation CyNNL fournie par `find_package` peut exposer le runtime sans exporter `cynnl::vk_headless`. Dans ce cas, utiliser le checkout source pour les outils GPU.

## API et sources

| Cible | Interface | Responsabilité |
|---|---|---|
| `cyndl::core` | [core.hpp](include/cyndl/core.hpp), [scene.hpp](include/cyndl/scene.hpp) | Modèle CPU, calcul des lobes, reconstruction, sérialisation, scène analytique |
| `cyndl::bake` | [bake.hpp](include/cyndl/bake.hpp), [headless.hpp](include/cyndl/headless.hpp) | Apprentissage offline, export et hôte de validation |
| `cyndl::vk` | [vk.hpp](include/cyndl/vk.hpp), [cyndl.slang](shaders/public/cyndl.slang) | Enregistrement Vulkan, inférence fusionnée, BDA, voie images |
| Outils | [bake.cpp](tools/bake.cpp), [bench.cpp](tools/bench.cpp), [lab.hpp](tools/lab.hpp) | CLI, timestamps GPU, comparaisons et images |
| Tests | [CPU](tests/cpu.cpp), [Vulkan](tests/vulkan.cpp), [CI](.github/workflows/cpu.yml) | Contrats numériques et régression |

```cpp
#include <cyndl/core.hpp>
#include <cyndl/scene.hpp>

cyndl::Extent size{160, 90};
auto g = cyndl::scene::gbuffer(size);
auto sun = cyndl::scene::lighting(0.5f);
cyndl::CpuNdlSession live({cyndl::Preset::Lite});
for (unsigned frame = 0; frame < 60; ++frame) {
    auto samples = cyndl::scene::samples(g, sun, 216, frame);
    live.train(samples);
}
auto image = live.renderLighting(size, g, sun, {cyndl::Resolution::Quarter, true});
auto baked = cyndl::CpuNdlSession::load("scene.cyndl");
auto evening = baked.renderLighting(size, g, cyndl::scene::lighting(0.65625f, 1));
```

Chaque pixel du G-Buffer contient la position monde, une profondeur linéaire positive, la normale monde et la direction surface-vers-œil unitaires, la rugosité, la métallicité, l’albédo linéaire et l’émission HDR. Reconstruire la position depuis la profondeur et la caméra en amont si nécessaire. Un fond de profondeur nulle conserve seulement son émission. Initialiser tous les champs avec des valeurs finies. L’hôte peut installer `setHostAllocator` et `setParallelExecutor` avant la création des objets. Les grands tableaux utilisent `cynnl::Vector`.

L’entrée commence par la position ramenée dans la boîte de scène, la vue, la normale, la rugosité et la métallicité. Le mode conditionné ajoute huit canaux, dans l’ordre `sunDir.xyz, timeOfDay, lamps[0..3]`. La contraction sphérique optionnelle utilise un rayon normalisé par la boîte. Elle réserve la moitié centrale de chaque axe à la sphère unité.

| Preset | HashGrid3D, deux features par niveau | Vue / normale | Rugosité | Couches cachées |
|---|---|---|---|---|
| Lite | 8 niveaux, 2¹³ entrées max. par niveau | SH2 / identité | OneBlob4 | 2 × 32 |
| Balanced | 10 niveaux, 2¹⁴ | SH3 / SH2 | OneBlob4 | 3 × 64 |
| Ultra | 12 niveaux, 2¹⁵ | SH3 / SH3 | OneBlob8 | 4 × 64 |

Le réseau utilise un encodage composite aligné sur 16, une grille half2 en inférence fusionnée, une activation Softplus en sortie, RelativeL2, Adam et une EMA configurable. Les cibles sont démultipliées. Le premier triplet intègre le facteur 1/π du diffus. Le second exclut le Fresnel de la première surface.

```text
F0  = lerp(0.04, albedo, metallic)
F   = F0 + (1 - F0) * (1 - saturate(dot(normal, view)))^5
HDR = albedo * (1 - metallic) * diffuseIncident + F * specularRadiance + emissive
```

Full, Half et Quarter divisent chaque axe par 1, 2 ou 4, en arrondissant vers le haut. Half et Quarter interpolent les quatre voisins de basse résolution. Les poids dépendent de la profondeur et de la normale, avec une pénalité supplémentaire de rugosité pour le spéculaire. La sortie `split` conserve les deux lobes avant remodulation. `Pixel::mirror` marque les pixels sous le seuil demandé. Le masque solaire optionnel attend les lobes du soleil direct sans occultation et une visibilité. Pour éviter une double occultation, entraîner ce cas avec le soleil direct sans ombre. La correction retranche uniquement la fraction occultée du soleil.

## Intégration Vulkan

Créer `VkNdlSession` avec le contexte externe de l’hôte et une configuration identique à celle du fichier. Dimensionner séparément les nombres maximaux de pixels évalués et d’échantillons d’apprentissage. Les tranches représentent des buffers de stockage contigus en disposition scalaire. Un `GBuffer` occupe 72 octets, un `Sample` 128, un `Pixel` 16 et une paire de lobes 24.

```cpp
cyndl::VkOptions opts;
opts.config = model.config();
opts.maxInferBatchSize = size.count();
opts.maxTrainBatchSize = 32768;
opts.training = !model.weightsFrozen();
cyndl::VkNdlSession session(externalContext, opts);
session.beginFrame(slot);
session.recordUpload(cmd, model, staging);
session.recordRenderLighting(cmd, {size, gbuffer, hdr, light, cyndl::Resolution::Half, split});
```

Le premier upload nécessite un `StagingRange` mappé d’au moins `network().uploadStagingBytes()` octets, avec usage transfert source. Garder la mémoire vivante jusqu’à la fin des commandes et vider les caches non cohérents avant soumission. Une session créée sans entraînement sert au rendu figé. Au fil des images, réutiliser la session, appeler `beginFrame` après la clôture du slot, puis enregistrer les passes. En mode OnlineLive, l’hôte produit ses `Sample` et appelle `recordTrain(cmd, samples, count, 2)` avant le rendu. Un compteur GPU optionnel active `recordTrainStepIndirect`. `recordInferIndirect` travaille sur les entrées déjà compactées et produit six floats par échantillon. Tous les enregistrements d’une session partagent des buffers de travail. Ordonner les commandes sur une file et synchroniser les consommateurs externes, les transitions d’images et la destruction depuis l’hôte. Le runtime ne soumet aucune commande et n’attend aucune clôture. Les erreurs C++ lèvent une exception.

- **Batch** utilise `recordInfer` fusionné. CyNNL sélectionne CoopVec, CoopMat ou FP16. DP4a peut être choisi explicitement.
- **Baking sur Radeon 1002:164e** utilise automatiquement FP16 pour l’apprentissage conditionné de largeur 64. Le [test comparatif](docs/mesures.md) a montré une divergence sur des runs longs en CoopMat. L’inférence et l’apprentissage Online restent en CoopMat sur cette puce.
- **Inline** demande `inlineBda=true`, BDA et `shaderInt64`. Importer `cyndl` avec les répertoires publics des deux bibliothèques. La variante CoopVec utilise `CYNDL_COOP=1` et la capacité `spvCooperativeVectorNV`. L’entrée de `cyndlEvalInline` suit `pack`. Les adresses correspondent à `inlineInferAddresses`. Le descripteur est obtenu via `makeInlineEvalDesc`.
- **Images** demande `imageInference=true` et le mode OnlineLive. CyNNL 0.4 accepte quatre images d’entrée et une image de sortie au maximum. Trois textures RGBA peuvent transporter les onze entrées et une sortie RGB peut recevoir un lobe. Le chemin standard par buffers traite 19 entrées et six sorties en une inférence.

## Direction et compatibilité des poids

Depuis la version 0.2.0, `Config::direction` accepte `DirectionEncoding::View` (V par défaut) et `DirectionEncoding::Reflection` (R, expérimental). [L’essai de reflet mobile](docs/reflets.md) détaille les mesures et les adaptations RayXel.

Le G-Buffer conserve toujours V, orienté vers la caméra. Pour R, seules les entrées 3 à 5 du réseau changent, avec `R = 2 * dot(N,V) * N - V`. L’encodage intervient à la préparation des cibles et à l’inférence. Le Fresnel utilise toujours V. Les appels recevant des entrées déjà préparées, notamment les images et l’inférence indirecte, doivent respecter la même convention que `cyndl::pack`.

Utiliser `CpuNdlSession::load(path, expectedConfig)` pour exiger une configuration exacte ou prendre `model.config()` après chargement. L’upload Vulkan rejette une configuration différente. Recompiler le code hôte et les shaders ensemble, les constantes de passe occupent désormais 128 octets.

## Baking et formats de poids

La CLI accepte `--backend auto|cpu|gpu`, `--preset lite|balanced|ultra`, `--steps`, `--batch`, `--spp`, `--device` et `--output`. Auto autorise le repli CPU, tandis que GPU impose le périphérique demandé. La CLI entraîne la scène fournie. Pour un autre niveau, fournir ses bornes et un callback `BakeOptions::sampler` qui remplit les échantillons avec leurs cibles et conditions. Varier les vues, le temps et les états des lampes qui seront utilisés. Le modèle d’exemple couvre une caméra fixe et une seule lampe active.

Le fichier `.cyndl` est une image d’inférence little-endian. Les architectures sont déterminées par le preset et la version du format.

| Octets | Contenu |
|---|---|
| 0–3 | ASCII `CNDL` |
| 4–19 | Quatre uint32 pour version 1 ou 2, preset 0–2, mode 0–1, flags contraction et EMA aux bits 0 et 1 |
| 20–47 | Sept float32 pour les bornes min/max XYZ et la décroissance EMA |
| 48–55 | Deux uint32 pour les nombres de paramètres de grille et de MLP |
| 56–59 en v2 uniquement | Schéma de direction uint32, 0 pour V et 1 pour R. La v1 implique V. L’export de V conserve la v1 |
| Dès 56 en v1 ou 60 en v2 | Poids FP16 de grille puis MLP, issus de l’EMA si active |
| 4 derniers octets | CRC32 CyNNL de tous les octets précédents |

Le chargement contrôle la limite de 4 Mio, le CRC, la version, les dimensions, les bornes et les poids finis. Il initialise les copies maître et EMA, synchronise les poids dérivés et fige le réseau. Les moments d’Adam ne sont pas exportés. La licence [MIT](LICENSE) couvre le code et les poids générés de l’exemple.

## Validation et limites

Pour [comparer les temps de CyNDL et du path tracer](docs/mesures.md#comparaison-avec-le-path-tracer), utiliser `--compare-pt` avec un modèle BakedConditioned. Le banc mesure toute l’image à 1, 4, 16, 64 et 256 chemins par pixel, puis le rendu figé et le mode Online avec entraînement. Le [CSV comparatif](docs/comparaison-pt.csv) donne les temps GPU et les erreurs par rapport à 256 chemins par pixel. Dans le banc classique, `trace_ms` mesure uniquement la production des cibles Online sur 1,5 % des pixels.

La scène partage le [traceur C++ et Slang](shaders/scene.h). Elle comprend des murs colorés, deux boîtes rugueuses, un sol en damier, une sphère métallique de rugosité 0,2, un soleil directionnel et une lampe ponctuelle. Le traceur échantillonne des lobes lambertiens et Phong normalisés avec visibilité explicite des deux lumières. Ce modèle analytique sert de référence à la scène. Les 1,5 % désignent des pixels de départ avec un chemin par pixel. Les rebonds et les segments de visibilité ajoutent des intersections.

Le banc mesure 45 images et change le soleil et la lampe à l’image 31. Il compare le rendu à une référence séparée de huit rebonds et 256 échantillons par pixel. L’apprentissage conditionné tire les centres de 128 intervalles horaires. Les tests utilisent les frontières 0,34375, 0,46875 et 0,65625 avec la lampe éteinte, puis allumée au dernier horaire. La référence est calculée dans une soumission distincte. Les images et la RMSE visuelle utilisent `sqrt(max(x,0)/(1+max(x,0)))`. Les tests de parité calculent la RMSE en HDR linéaire.

Voir les [mesures GPU](docs/mesures.md) et les [36 configurations détaillées](docs/benchmarks.csv). Les reflets rapides et les occultations fines restent approximatifs. Les poids ne permettent pas de déduire une géométrie ou une lumière absente de l’apprentissage. La CI CPU récupère le commit CyNNL local épinglé. Pour un dépôt privé, définir le secret GitHub Actions `CYNNL_READ_TOKEN` avec accès en lecture.
