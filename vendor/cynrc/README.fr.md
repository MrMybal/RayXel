<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel (HTML local)</a><br>
      <a href="https://github.com/MrMybal/CyNRC">Dépôt</a><br><br>
      <sub>README</sub><br><a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNRC</strong><br><sub>Cy Neural Radiance Cache</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>CyNRC 0.2.0</strong></a><br><strong>Distribution des sources</strong></p>
      <p><a href="https://github.com/MrMybal/CyNRC/archive/refs/heads/main.zip">Télécharger les sources</a><br><sub>C++20 · Vulkan 1.3 optionnel</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNRC — Cy Neural Radiance Cache</h1>

Bibliothèque de cache de radiance neuronal indépendante du moteur, destinée aux développeurs de rendu. CyNRC apprend en ligne l’illumination dynamique à plusieurs rebonds et propose des sessions CPU de référence, des requêtes wavefront Vulkan, une évaluation Slang inline et une GI raster. Elle s’appuie sur [CyNNL](https://github.com/MrMybal/CyNNL) pour les encodages neuronaux, les MLP, l’optimisation et l’EMA.

> **Distribution des sources · 0.2.0**
>
> Compilez la bibliothèque et les exemples depuis les sources. Consultez les [notes de version et limites actuelles](VERSION.fr.md). Le manuel hors ligne utilise **CyDoc 0.2.0**, distinct de la version de la bibliothèque CyNRC.

[![Véritable rendu Cornell Box 512 × 512 utilisant CyNRC après 30 images d’entraînement](Documentation/DocData/assets/cornell-cache.png)](Documentation/DocData/assets/cornell-cache.png)

## Fonctionnement

Le moteur hôte trace des suffixes d’entraînement sélectionnés pendant que les chemins de rendu interrogent le cache de radiance appris. La factorisation de la réflectance sépare les textures de surface de l’éclairage appris. Le moteur conserve la géométrie, l’échantillonnage des matériaux, l’éclairage direct, la propriété Vulkan et la soumission des commandes ; CyNRC résout les requêtes et entraîne le cache.

| Intégration | Utilisation |
| --- | --- |
| Path tracing wavefront | Ajouter des requêtes de surface et accumuler la radiance du cache dans un tampon HDR |
| Slang inline | Interroger les poids synchronisés FP16 ou à vecteurs coopératifs dans un shader hôte |
| GI raster | Interroger un G-buffer en pleine, demi ou quart de résolution et reconstruire l’éclairage indirect par suréchantillonnage bilatéral guidé par profondeur et normale |

## Fonctionnalités

- **Entraînement en ligne** : résolution des cibles par suffixes, amorçage terminal, Adam et EMA via CyNNL.
- **Normalisation spatiale** : AABB, contraction sphérique et contraction logarithmique.
- **Radiométrie** : démodulation/remodulation par l’albédo, cache total ou indirect seul, filtrage des valeurs non finies et plafonnement HDR.
- **Trois préréglages** : Ultra, Balanced et Lite, avec budgets d’entraînement et de mémoire configurables.
- **Exemples de rendu** : Cornell Box, lumières mobiles, GI raster et benchmarks par timestamps GPU.
- **Manuel bilingue** : guides, contrats d’intégration, API publique et exemples de performances en anglais et français.

---

## Installation

Il s’agit d’une bibliothèque C++ avec des exemples à compiler. Téléchargez ou clonez le dépôt complet. Pour lire le manuel, ouvrez [Documentation/Documentation.html](Documentation/Documentation.html#/fr/overview) localement et conservez tout le dossier `Documentation/`. La vue des sources GitHub n’exécute pas le lecteur HTML. La lecture ne nécessite ni Node.js ni serveur web.

## Sources, compilation et bibliothèques nécessaires

Utilisez un compilateur C++20, **CMake 3.23+**, **Ninja** et un dépôt **CyNNL** voisin. La compilation GPU nécessite aussi un pilote Vulkan 1.3 et slangc 2026.23.1 (passez `-DCYNNL_SLANGC_PATH=...`, ou laissez le CMake de CyNNL le détecter ou le télécharger). Sous Windows, utilisez un terminal développeur Visual Studio.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNRC.git
cd CyNRC
cmake --preset cpu-release -DCYNNL_DIR=../CyNNL
cmake --build --preset cpu-release
ctest --preset cpu-release --output-on-failure
```

La cible CPU `cynrc::core` ne nécessite ni Vulkan ni Slang. `cpu-debug` compile la configuration Debug et `cpu-asan` ajoute AddressSanitizer (et UBSan avec GCC/Clang). Liez `cynrc::vk` pour l’intégration GPU. Le projet utilise actuellement les cibles sources plutôt qu’un paquet install/export.

<details>
<summary><strong>Compilation Vulkan, exemple et benchmarks</strong></summary>

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release
ctest --preset vk-release --output-on-failure
./build/vk-release/bench/cynrc-bench --skip-bench --dump-images build/cornell --cornell-res 512
./build/vk-release/bench/cynrc-bench --only-bench
```

Sous Windows, utilisez `build/vk-release/bench/cynrc-bench.exe`. CyNRC nécessite CyNNL 0.4.0 ou plus récent ; pour utiliser un paquet CyNNL installé au lieu du dépôt voisin, passez `-DCYNRC_USE_INSTALLED_CYNNL=ON`. Définissez `CYNRC_VK_DEVICE` avec une partie du nom du périphérique pour l’exemple et les tests GPU ; `CYNNL_VK_VALIDATION=1` active la couche de validation Khronos et `CYNNL_VK_DISABLE=push,coopvec,coopmat` exerce les solutions de repli ; `CYNRC_VK_FORCE_COMMON=1` fait passer les tests GPU par le chemin commun forcé et `CYNRC_VK_SPIRV_FROM_DIR=1` charge les programmes de CyNRC depuis les fichiers SPIR-V de la construction. `-DCYNRC_EMBED_SPIRV=OFF` construit `cynrc_vk` sans SPIR-V embarqué : l’hôte fournit les programmes ([manifeste de construction](docs/BuildManifest.fr.md)). `python scripts/validate_cyngine.py` construit et teste avec la chaîne d’outils et les paliers de Cyngine. Remplacez le compilateur de shaders avec `-DCYNNL_SLANGC_PATH=...` si nécessaire.

</details>

Le manuel contient les [guides d’intégration](Documentation/Documentation.html#/fr/integration), l’[API publique](Documentation/Documentation.html#/fr/public-api) et la [méthode de mesure et les résultats des benchmarks](Documentation/Documentation.html#/fr/performance). La chaîne de génération documentaire est décrite séparément dans [.CyDocBuild/README.md](.CyDocBuild/README.md).

---

## Licence

CyNRC utilise la [licence MIT](LICENSE). Conservez les [notices tierces complètes](THIRD_PARTY_NOTICES.md) lors de la redistribution des composants concernés.

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [CyNNL](https://github.com/MrMybal/CyNNL) | [MIT](licenses/CyNNL-MIT.txt) | Exécution neuronale ; CPU et GPU optionnel |
| [doctest 2.4.11](https://github.com/doctest/doctest/tree/v2.4.11) | [MIT](licenses/doctest-MIT.txt) | Tests uniquement |
| [volk](https://github.com/zeux/volk) | [MIT](licenses/volk-MIT.txt) | Chargeur Vulkan optionnel |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT, selon le fichier](licenses/Vulkan-Headers-NOTICE.md) | En-têtes GPU optionnels |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 WITH LLVM-exception](licenses/Slang-LICENSE.txt) et notices incluses | Compilateur à la génération |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](licenses/CyDoc-MIT.txt) | Lecteur et génération du manuel |
| [marked](https://github.com/markedjs/marked) | [MIT](licenses/marked-MIT.txt) | Génération documentaire |
| [Prism](https://github.com/PrismJS/prism) | [MIT](licenses/Prism-MIT.txt) | Coloration à la génération |
| [esbuild](https://github.com/evanw/esbuild) | [MIT](licenses/esbuild-MIT.txt) | Assemblage documentaire |

## Références et liens

- [English manual](Documentation/Documentation.html#/en/overview) · [Manuel français](Documentation/Documentation.html#/fr/overview)
- [Dépôt des sources](https://github.com/MrMybal/CyNRC) · [Suivi des problèmes](https://github.com/MrMybal/CyNRC/issues)
- [Real-time Neural Radiance Caching for Path Tracing](https://research.nvidia.com/publication/2021-06_real-time-neural-radiance-caching-path-tracing) — Müller et al., SIGGRAPH 2021.
- [Mip-NeRF 360](https://jonbarron.info/mipnerf360/) — contexte de la contraction des scènes non bornées.
