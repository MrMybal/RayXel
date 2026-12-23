<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel (ouvrir localement)</a><br>
      <a href="https://github.com/MrMybal/CyNM">Dépôt</a><br><br>
      <sub>README</sub><br><a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyNM</strong><br>Cy Neural Materials</td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.3.1</strong></a></p>
      <p><sub>Distribution</sub><br>Compilation des sources</p>
    </td>
  </tr>
</table>

<h1 align="center">CyNM — Cy Neural Materials</h1>

CyNM est une bibliothèque de matériaux C++20 indépendante du moteur, destinée aux développeurs de rendu. Distillez vos matériaux, ou quatre références procédurales, en réseaux compacts, évaluez des paramètres PBR une seule fois par pixel raster ou une BRDF neuronale réciproque par rebond de path tracing. Le runtime Vulkan 1.3 optionnel utilise Slang et un périphérique appartenant à l’application.

> **0.3.1 · Distribution des sources**
>
> Compilez les sources et validez le backend choisi sur votre matériel. Consultez les [notes de version et limites de représentation](VERSION.fr.md). CyNM 0.3.1, sa dépendance CyNNL 0.4.2 et le lecteur documentaire CyDoc 0.2.0 ont des versions distinctes.

[![Vrais rendus GPU de sphères : référence, mode paramétrique, mode BRDF et repli GGX en raster et en path tracing](assets/screenshots/comparison.png)](assets/screenshots/comparison.png)

## Utiliser CyNM dans un moteur de rendu

**NeuralParametric** prédit quatorze valeurs PBR bornées à partir des UV, de la direction de vue et du LoD. Réutilisez ces paramètres pour chaque lumière du pixel. **NeuralBrdf** utilise des caractéristiques directionnelles symétriques et une modulation positive bornée d’une enveloppe analytique. Son guide cosinus/GGX possède une PDF de mélange exacte ; l’estimateur de chemins est non biaisé pour la BRDF CyNM représentée. La distillation conserve une erreur d’approximation vis-à-vis de sa référence.

La peinture automobile, le velours irisé, le métal brossé et le tissu tissé intégrés ne demandent aucun asset externe. Leurs apparences paramétriques et leurs BRDF réciproques constituent deux contrats apparentés, pas des fonctions identiques. Les graphes de référence compacts actuels ne démontrent pas de gain de vitesse neuronal. Consultez le [contexte des performances](Documentation/Documentation.html#/fr/performance) et les [mesures brutes RTX 3090](benchmarks/rtx3090.csv).

## Fonctionnalités

- `cynm::core` et `cynm::bake` utilisables sur CPU seul, sans besoin de Vulkan, Slang, Python, CUDA ou PyTorch.
- Distillation CPU/GPU via CyNNL 0.4.2 inchangé : MultiResGrid2D (périodique, sans couture entre les tuiles), SH2, OneBlob, Adam, EMA et QAT optionnel.
- Cuisson de vos propres matériaux : dérivez de `MaterialSource` et écrivez une seule fonction, la BRDF ([guide](Documentation/Documentation.html#/fr/baking)). L’enveloppe et le repli sont ajustés pour vous.
- Grille réglable : 64 cellules par tuile pour les matériaux lisses, 256 pour les paillettes et les fils, jusqu’à 1024. Le rapport de qualité dit quelle part du motif est conservée.
- Inférence Vulkan FP16, DP4a, CoopMat et CoopVec par les kernels par lots de CyNNL, compteurs indirects et BufferSlices actifs sans copie ou adresses de périphérique pour Slang inline, avec une seule interface pour les chemins commun et CoopVec.
- Assets `.cynm` versionnés avec CRC32, réseau `.cynnl` embarqué, valeurs PBR de repli, enveloppe énergétique et guide d’échantillonnage ajusté.
- Profils Tiny 2×16, Small 2×32 et Medium **3×64**. Medium garde 3×64 pour que les assets existants restent valides ; CyNNL accepte aussi la largeur 48.
- Échantillonnage cosinus/GGX exact, repli analytique, benchmarks CSV et exports comparatifs de sphères en PPM.

---

## Installation

Prévoyez un compilateur C++20, CMake 3.23+ et Ninja. La compilation Vulkan demande aussi un périphérique/pilote Vulkan 1.3 et Slang ; la compilation CPU n’en a pas besoin. Sous Windows, partez d’un terminal développeur Visual Studio x64. Aucun téléchargement applicatif CyNM précompilé n’est fourni.

Clonez CyNNL à côté de CyNM, ou définissez `CYNNL_DIR` vers un checkout existant, 0.4.2 ou plus récent (ou configurez avec `-DCYNM_FIND_CYNNL=ON` et un `CMAKE_PREFIX_PATH` vers un CyNNL 0.4.2 installé) :

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNM.git
cd CyNM
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
build/cpu-release/cynm-bake --backend cpu --reference car-paint --mode brdf --output paint.cynm
```

Sous Windows, les exécutables portent l’extension `.exe`. CyNNL est consommé avec `add_subdirectory`, sans copie ni modification de son code. La configuration sans affichage ne télécharge aucune dépendance GPU ou de test optionnelle. Le [guide de compilation](Documentation/Documentation.html#/fr/quickstart) détaille les options et le périmètre des plateformes.

<details>
<summary>Compilation Vulkan, intégration et commandes de rendu</summary>

```sh
cmake --preset vk-release -DCYNNL_DIR=../CyNNL
cmake --build --preset vk-release --parallel
ctest --preset vk-release
build/vk-release/cynm-bake --backend gpu --all --output materials
build/vk-release/cynm-bench --backend gpu --csv gpu.csv
build/vk-release/cynm-bench --backend gpu --render-only --dump-images out/raster --spp 1024
build/vk-release/cynm-bench --backend gpu --render-only --dump-images out/path --renderer path --spp 256
```

CyNNL recherche ou télécharge ses dépendances Vulkan-Headers, volk et Slang aux versions fixées. Pour choisir un compilateur installé, passez `-DCYNNL_SLANGC_PATH=/path/to/slangc`. `CYNM_VK_DEVICE` sélectionne une sous-chaîne sensible à la casse du nom du périphérique pour les CLI et tests. Cette variable ne choisit pas le périphérique fourni par un moteur.

```cmake
set(CYNM_ENABLE_VULKAN OFF CACHE BOOL "") # intégration CPU seule optionnelle
add_subdirectory(path/to/CyNM)
target_link_libraries(my_renderer PRIVATE cynm::core) # ou cynm::bake / cynm::vk
```

Avec un CyNNL installé (`-DCYNM_FIND_CYNNL=ON`), `cmake --install` fournit aussi `find_package(CyNM 0.3 CONFIG COMPONENTS vk)`.

Respectez les [contrats d’intégration](Documentation/Documentation.html#/fr/integration) pour la durée de vie des assets, l’isolation des workers CPU et la synchronisation Vulkan. Les en-têtes publics sont sous `include/cynm/` ; les modules de shaders publics sont sous `shaders/public/`.

</details>

## Lire le manuel

Clonez ou téléchargez le dépôt et ouvrez **`Documentation/Documentation.html`** dans un navigateur. Conservez son dossier `DocData/` complet. La lecture ne demande ni Node.js, ni serveur, ni CDN, ni compte. La visionneuse de fichiers GitHub n’exécute pas le lecteur HTML.

Le manuel anglais/français complet couvre le baking, les quatre références, l’intégration raster et path tracing, les lots Vulkan, les shaders inline, le conteneur et le dépannage. Les instructions techniques pour agents restent dans le fichier séparé `Documentation/DocAI.md`. CyDoc 0.2.0 est une dépendance documentaire, pas une dépendance du runtime C++.

---

## Licence

CyNM utilise la [licence MIT](LICENSE). Conservez les notices tierces applicables lors de la distribution des dépendances ou du lecteur généré.

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [CyNNL 0.4.2](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Inférence et entraînement neuronaux C++ ; requis |
| [Vulkan-Headers 1.4.350](https://github.com/KhronosGroup/Vulkan-Headers) | [Notices MIT / Apache-2.0](https://github.com/MrMybal/CyNNL/tree/main/third_party) | En-têtes de la compilation Vulkan optionnelle |
| [volk 1.4.350](https://github.com/zeux/volk) | [MIT](https://github.com/MrMybal/CyNNL/tree/main/third_party) | Chargeur Vulkan optionnel |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/releases/tag/v2026.23.1) | [MIT et notices des composants](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Compilateur de shaders GPU à la compilation |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Outillage documentaire et lecteur distribué |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | [Notices MIT](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Compilation, coloration et assemblage de la documentation |

## Références et liens

- [Manuel français — ouvrir le HTML téléchargé](Documentation/Documentation.html#/fr/overview)
- [Notes de version](VERSION.fr.md)
- [Dépôt des sources](https://github.com/MrMybal/CyNM) · [Suivi des problèmes](https://github.com/MrMybal/CyNM/issues)
- Références conceptuelles : [Zeltner et al.](https://arxiv.org/abs/2305.02678), [Weinreich et al.](https://arxiv.org/abs/2311.16121). Aucun code des articles ni poids préentraîné n’est inclus.
