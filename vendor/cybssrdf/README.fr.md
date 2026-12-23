<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel (ouvrir en local)</a><br>
      <a href="https://github.com/MrMybal/CyBSSRDF">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyBSSRDF</strong><br>Diffusion sous la surface
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br>Distribution des sources</p>
    </td>
  </tr>
</table>

<h1 align="center">CyBSSRDF</h1>

CyBSSRDF est une bibliothèque C++20 qui modélise le trajet de la lumière dans les objets translucides. Elle apprend à partir de marches aléatoires dans le volume et estime la lumière émergente selon la courbure, l’épaisseur et la direction de vue. Elle s’intègre à un moteur de tracé de chemins ou de rastérisation temps réel avec [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL).

> **0.1.0 · Distribution des sources**
>
> Compilez depuis les sources. Consultez les [notes de version et limites](VERSION.fr.md) avant de choisir le mode d’inférence GPU.

<p align="center">
  <img src="Documentation/DocData/assets/renders/cybssrdf_pt.png" width="640" alt="Sphère de peau, lame d’épaisseur variable et cylindre de cire à contre-jour, rendus avec le réseau Balanced"><br>
  <sub>Balanced · PathTraceSurrogate · 32 échantillons par pixel</sub>
</p>

## Choisir un mode de rendu

L’image provient du banc d’essai Vulkan. Comparez la lumière qui traverse la lame mince au centre avec le bord de la sphère pleine. La [comparaison interactive](Documentation/Documentation.html#/fr/compare/reference) reprend la même scène pour la marche aléatoire, Burley et le modèle neuronal.

| Mode | Résultat de la bibliothèque | Rôle du moteur de rendu |
| --- | --- | --- |
| `PathTraceSurrogate` | Décalage dans le plan tangent, densité et poids RVB issus de deux lobes anisotropes | Sonder la surface et combiner les échantillons |
| `RealTimeEval` | Deux empreintes de filtre, poids chromatiques et transmission à contre-jour | Filtrer la lumière incidente et tenir compte de la visibilité |
| `AnalyticalBurley` | Référence analytique sans poids entraînés | Évaluer les mêmes requêtes sans fichier de modèle |

L’outil d’entraînement utilise cinq formes de calibration pour les réseaux Tiny (2 × 16), Balanced (2 × 32) et Ultra (3 × 48). Choisissez la peau, la cire, le marbre, le jade, la feuille ou la distribution Universal. Le fichier `.cybssrdf` regroupe le réseau et les métadonnées avec des contrôles CRC32. L’entraînement et l’inférence sur CPU fonctionnent sans Vulkan, CUDA ni Python.

---

## Installation

Prévoyez CMake 3.23 ou ultérieur, Ninja et des compilateurs C et C++20. Sous Windows, utilisez l’invite développeur x64 de Visual Studio. Clonez les deux projets côte à côte dans un dossier neuf. La révision de CyNNL est celle utilisée par l’intégration continue.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout --detach e2d1a90b2505ab5409361ef04d010060493e0131
git clone https://github.com/MrMybal/CyBSSRDF.git
cd CyBSSRDF
cmake --preset cpu-release
cmake --build --preset cpu-release --parallel
ctest --preset cpu-release
./build/cpu-release/cybssrdf-bake --backend cpu --preset tiny --material skin --steps 8 --batch 64 --output build/cpu-release/smoke.cybssrdf
```

La dernière commande écrit un petit modèle de peau après huit étapes. Utilisez-le avec [l’exemple C++](Documentation/Documentation.html#/fr/cpu/example). Pour une comparaison visuelle pertinente, prolongez l’entraînement ou lancez le banc d’essai.

### Lire le manuel hors ligne

Conservez le dossier `Documentation/` entier et ouvrez [Documentation.html](Documentation/Documentation.html#/fr/overview) dans un navigateur après le clonage. GitHub affiche le code HTML. Le sélecteur de langue permet de passer du français à l’anglais.

### Intégration CMake

Réglez `CYNNL_DIR` si la dépendance se trouve ailleurs que dans `../CyNNL`. En l’absence du dossier source, CMake utilise `find_package(CyNNL 0.4 CONFIG)`. Ajoutez CyBSSRDF avec `add_subdirectory` et liez les cibles utiles.

- [`cybssrdf::core`](Documentation/Documentation.html#/fr/cpu) — sessions CPU, géométrie, échantillonnage, marches aléatoires et fichiers de modèle.
- [`cybssrdf::bake`](Documentation/Documentation.html#/fr/bake) — entraînement CPU et Vulkan en option avec gradients de sortie CyNNL.
- [`cybssrdf::vk`](Documentation/Documentation.html#/fr/vulkan) — sessions Vulkan, enregistrement de commandes et évaluation directe en Slang.

<details>
<summary>Compiler pour Vulkan, entraîner un modèle de peau et rendre la scène</summary>

Utilisez Vulkan 1.3 ou 1.4 et Slang. CyNNL trouve `slangc` dans le PATH, via `CYNNL_SLANGC_PATH` ou par téléchargement de la version prévue sur les plateformes compatibles. Le banc d’essai exige les adresses de tampons sur le périphérique. Il entraîne ses propres modèles Universal.

```sh
cmake --preset vk-release
cmake --build --preset vk-release --parallel
ctest --preset vk-release
./build/vk-release/cybssrdf-bake --backend gpu --preset balanced --material skin --steps 400 --batch 4096 --walks 32 --output skin.cybssrdf
./build/vk-release/cybssrdf-bench --dump-images build/manual-renders --spp 4 --dump-width 640
```

Le banc d’essai écrit cinq fichiers PPM dans `build/manual-renders`. Consultez les [mesures et configurations matérielles](docs/BENCHMARKS.fr.md). Pour distribuer le SPIR-V séparément, utilisez [`vk-noembed`](Documentation/Documentation.html#/fr/vulkan/external).

</details>

---

## Licence

CyBSSRDF est distribué sous [licence MIT](LICENSE). Conservez les notices applicables lors de la redistribution des composants.

| Bibliothèque et source | Licence et notices | Utilisation |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL/tree/e2d1a90b2505ab5409361ef04d010060493e0131) | [MIT](https://github.com/MrMybal/CyNNL/blob/e2d1a90b2505ab5409361ef04d010060493e0131/LICENSE) | Inférence et entraînement |
| [Vulkan-Headers 1.4.350](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT](https://github.com/MrMybal/CyNNL/blob/e2d1a90b2505ab5409361ef04d010060493e0131/third_party/vulkan-headers/LICENSE.md) | En-têtes optionnels via CyNNL |
| [volk 1.4.350](https://github.com/zeux/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/e2d1a90b2505ab5409361ef04d010060493e0131/third_party/volk/LICENSE.md) | Chargeur Vulkan optionnel via CyNNL |
| [Slang 2026.23.1](https://github.com/shader-slang/slang/releases/tag/v2026.23.1) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/v2026.23.1/LICENSE) | Compilation des shaders |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Génération du manuel et lecteur hors ligne |
| [marked](https://github.com/markedjs/marked), [Prism](https://github.com/PrismJS/prism), [esbuild](https://github.com/evanw/esbuild) | MIT · [marked et notice Markdown](Documentation/DocData/assets/licenses/marked.txt) · [Prism](Documentation/DocData/assets/licenses/prismjs.txt) · [esbuild](Documentation/DocData/assets/licenses/esbuild.txt) | Markdown, coloration et assemblage du manuel uniquement |

## Références

- [Manuel](Documentation/Documentation.html#/fr/overview) · [Architecture et format de fichier (anglais)](docs/ARCHITECTURE.md) · [Mesures](docs/BENCHMARKS.fr.md)
- [Modules Slang](shaders/public) · [En-têtes C++](include/cybssrdf) · [Signaler un problème](https://github.com/MrMybal/CyBSSRDF/issues)
- Vicini et al., *A Learned Shape-Adaptive Subsurface Scattering Model*, SIGGRAPH 2019.
