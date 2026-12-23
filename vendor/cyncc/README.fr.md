<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel hors ligne</a><br>
      <a href="https://github.com/MrMybal/CyNCC">GitHub</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNCC</strong><br>
      <sub>C++20 · Vulkan · Slang</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a><br><strong>SOURCES</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNCC — Cy Neural Caustics Cache</h1>

CyNCC est une bibliothèque C++20 qui restitue les motifs lumineux projetés par le verre, l’eau et le métal poli. Elle apprend à partir des impacts de photons à mesure que la scène évolue. Un moteur de tracé de chemins peut interroger le cache à chaque impact diffus. Un moteur de rendu différé peut ajouter sa contribution à partir du G-buffer.

> **0.1.0 · Distribution des sources**
>
> Commencez par l’exemple CPU ou compilez l’outil de mesure Vulkan pour reproduire les images ci-dessous. Consultez les [notes de version et les limites d’intégration](VERSION.fr.md).

[![Lumière concentrée par une sphère, un anneau doré et une surface d’eau sur un sol en damier](Documentation/DocData/assets/cyncc_combined_30f.png)](Documentation/DocData/assets/cyncc_combined_30f.png)

*Scène de démonstration après 30 images avec le préréglage Ultra et 65 536 photons par image.*

## Des photons à l’éclairage d’un point

Émettez des photons depuis la source et suivez-les après une ou plusieurs réflexions ou réfractions. Sur la surface diffuse, enregistrez la position, la normale et le flux RVB de chaque impact. CyNCC estime l’éclairement à deux échelles spatiales et entraîne un petit réseau [CyNNL](https://github.com/MrMybal/CyNNL). Des échantillons pris dans les zones non éclairées aident le réseau à délimiter le motif.

| Une image · 65 536 photons | CyNCC · image 30 | Référence · 10 millions de photons |
| --- | --- | --- |
| [![Impacts colorés individuels](Documentation/DocData/assets/raw_photons_64k.png)](Documentation/DocData/assets/raw_photons_64k.png) | [![Arc continu appris à l’intérieur de l’anneau](Documentation/DocData/assets/cyncc_combined_30f.png)](Documentation/DocData/assets/cyncc_combined_30f.png) | [![Référence calculée depuis la lumière pour la même scène](Documentation/DocData/assets/gt_caustics_10M.png)](Documentation/DocData/assets/gt_caustics_10M.png) |

Comparez l’arc lumineux à l’intérieur de l’anneau. La référence emploie beaucoup plus de photons pour révéler la forme que le cache estime au fil des images. Le [manuel](Documentation/Documentation.html#/fr/compare/reference) propose un séparateur mobile et deux vues de l’eau en mouvement.

## Choisir une intégration

| Mode | Point d’entrée | Utilisation |
| --- | --- | --- |
| CPU | [`CpuNccSession`](include/cyncc/core/cpu_session.hpp) | Entraîner, examiner ou sauvegarder un cache sans GPU. |
| File Vulkan | [`recordQueryIndirect`](include/cyncc/vk/session.hpp) | Regrouper les impacts diffus et ajouter leurs contributions aux pixels HDR. |
| Appel direct en Slang | [`cynccEvalInlineDevice`](shaders/public/cyncc.slang) | Évaluer un impact dans votre shader à partir d’une adresse GPU. |
| Rastérisation | [`recordRasterCaustics`](include/cyncc/vk/session.hpp) | Échantillonner le G-buffer en pleine résolution, à la moitié ou au quart sur chaque axe. |

Commencez par `Balanced`. Choisissez `Lite` pour un réseau plus compact avec un pas d’entraînement par image, ou `Ultra` pour un réseau plus grand. Consultez les [préréglages](Documentation/Documentation.html#/fr/tuning/presets) et les [exemples de mesures](bench/RESULTS.md).

---

## Installation

Utilisez une chaîne de compilation C++20 avec un compilateur C, Ninja et CMake 3.25 ou plus récent pour les préréglages. Sous Windows, ouvrez une invite de commandes développeur x64. La version CPU demande CyNNL 0.4.0 et fonctionne sans SDK Vulkan. Le calcul GPU nécessite un pilote compatible Vulkan 1.3 et le compilateur Slang.

Clonez les deux projets dans le même dossier parent.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git clone https://github.com/MrMybal/CyNCC.git
cd CyNCC
```

Après le clonage, ouvrez [Documentation.html](Documentation/Documentation.html#/fr/overview) dans votre navigateur. Conservez l’intégralité du dossier `Documentation/`. Sur GitHub, la vue du fichier affiche le code HTML.

## Compiler et exécuter

### CPU

```sh
cmake --preset cpu-release
cmake --build build/cpu-release --parallel
ctest --test-dir build/cpu-release --output-on-failure
```

Essayez [l’exemple CPU complet](Documentation/Documentation.html#/fr/cpu/example). Pour utiliser une autre copie de CyNNL, indiquez son chemin absolu avec `-DCYNNL_DIR=...` lors de la configuration.

### Vulkan

```sh
cmake --preset vk-release
cmake --build build/vk-release --parallel
ctest --test-dir build/vk-release --output-on-failure
./build/vk-release/bench/cyncc-bench --dump-only --dump-images out/ppm
```

Sous Windows, l’exécutable s’appelle `cyncc-bench.exe`. Définissez `CYNNL_SLANGC_PATH` pour choisir un `slangc` local et `CYNNL_FETCH_SLANG=OFF` pour désactiver le téléchargement automatique du compilateur. L’outil écrit huit images PPM. Omettez `--dump-only` pour inclure les mesures de temps.

### Lier votre moteur

Placez CyNCC et CyNNL dans `external/`. Pour utiliser uniquement le CPU, configurez le projet avec `-DCYNCC_ENABLE_VULKAN=OFF`.

```cmake
add_subdirectory(external/CyNCC)
target_link_libraries(my_engine PRIVATE cyncc::core)
```

Pour Vulkan, activez cette option et liez `cyncc::vk`. Le [guide de compilation](Documentation/Documentation.html#/fr/build/link) explique aussi comment utiliser un paquet CyNNL installé.

---

## Licence

CyNCC est sous [licence MIT](LICENSE). Conservez les notices applicables aux dépendances lors de toute redistribution.

| Bibliothèque · sources | Licence · texte | Utilisation |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Réseaux, entraînement et inférence sur CPU et GPU |
| [doctest 2.4.11](third_party/doctest/doctest.h) | [MIT](third_party/doctest/LICENSE.txt) · [Boost 1.0](https://www.boost.org/LICENSE_1_0.txt)¹ | Tests uniquement |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/vulkan-headers/LICENSE.md) | En-têtes fournis par CyNNL pour Vulkan |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/third_party/volk/LICENSE.md) | Chargement de Vulkan par CyNNL |
| [Slang](https://github.com/shader-slang/slang) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilation des shaders Vulkan avec slangc 2026.23.1 |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Génération du manuel et lecteur distribué |
| [Marked](https://github.com/markedjs/marked) | [MIT + Markdown](Documentation/DocData/assets/licenses/marked.txt) | Conversion du Markdown à la génération |
| [Prism](https://github.com/PrismJS/prism) · [esbuild](https://github.com/evanw/esbuild) | [MIT](Documentation/DocData/assets/licenses/prismjs.txt) · [MIT](Documentation/DocData/assets/licenses/esbuild.txt) | Coloration syntaxique et assemblage du lecteur |

¹ L’en-tête de doctest indique que certaines parties proviennent de Catch et de lest sous licence Boost Software License.

## Références

[Manuel hors ligne](Documentation/Documentation.html#/fr/overview) · [En-têtes C++](include/cyncc) · [Modules Slang](shaders/public) · [Outil de mesure](bench/main.cpp) · [Suivi des problèmes](https://github.com/MrMybal/CyNCC/issues)
