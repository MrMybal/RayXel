<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel</a><br>
      <a href="https://github.com/MrMybal/CyNDL">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNDL</strong><br><sub>Cy Neural Deferred Lighting</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.3.0</strong></a><br><strong>DISTRIBUTION SOURCE</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNDL — Cy Neural Deferred Lighting</h1>

CyNDL est une bibliothèque C++20 pour les moteurs de rendu. Elle apprend l’éclairage des surfaces visibles à partir de chemins tracés et reconstruit une image HDR linéaire depuis un G-buffer. Le moteur fournit la visibilité primaire. Les versions CPU et Vulkan partagent la même configuration de modèle.

Le [guide de préentraînement Game Balanced](docs/pretraining.fr.md) décrit le contrat RayXel, la comparaison C++ / PyTorch, la reprise et le chargement Vulkan des poids Quality v5.
Le [bilan sur Sponza et Jungle Ruins](docs/pilote-rayxel.fr.md) présente les entraînements sur L4 et les résultats du rendu sur RTX 3090.

> **CyNDL 0.3.0 exige CyNNL 0.4.x.** La révision indiquée ci-dessous est la 0.4.0. Consultez les [notes de version et limites](VERSION.fr.md) et le [suivi des problèmes](https://github.com/MrMybal/CyNDL/issues).

<p align="center"><a href="Documentation/Documentation.html#/fr/overview/compare"><img src="Documentation/DocData/assets/images/showcase.png" width="512" alt="Éclairage à deux réseaux sur une sphère de verre et un panneau métallique dans RayXel Showcase"></a></p>

Scène Showcase de RayXel, 512 × 512, avec un réseau diffus et un réseau pour les reflets et la transmission. Comparez le reflet du grand panneau avec la [référence path tracée à 512 échantillons par pixel avec OIDN](Documentation/DocData/assets/images/reference.png).

## Choisir un mode d’éclairage

| Besoin | Point de départ |
| --- | --- |
| Actualiser la lumière à partir de nouveaux échantillons | [`CpuNdlSession`](include/cyndl/core.hpp) · `OnlineLive` |
| Faire varier le soleil et quatre lampes avec des poids figés | [`BakeOptions`](include/cyndl/bake.hpp) · `BakedConditioned` |
| Distinguer transmission et reflets | [`QualityModel`](include/cyndl/quality.hpp) · un ou deux réseaux |
| Guider le diffus et stabiliser les reflets en mouvement | [`VkQualitySession`](include/cyndl/quality_vk.hpp) · GTAO et SSGI facultatifs |

Un modèle figé ne demande aucun nouveau rayon d’éclairage. Il peut perdre des détails sur les vues inédites, les occultations et les reflets fins. Le profil Vulkan guidé accepte la lumière indirecte fournie par le moteur. Ses effets en espace écran sont désactivés par défaut et exploitent uniquement les surfaces voisines visibles.

---

## Installation

Utilisez Git, CMake 3.23 ou ultérieur, Ninja et un compilateur C++20. La version CPU fonctionne sans Vulkan. Exécutez ces commandes dans un nouveau dossier pour préserver votre copie de travail de CyNNL.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout --detach e2d1a90b2505ab5409361ef04d010060493e0131
git clone https://github.com/MrMybal/CyNDL.git
cd CyNDL
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNDL_ENABLE_VULKAN=OFF -DCYNNL_DIR=../CyNNL
cmake --build build/cpu --parallel 2
ctest --test-dir build/cpu --output-on-failure --parallel 1
```

Créez un petit modèle sur CPU. Deux pas d’apprentissage permettent de vérifier la création du fichier. Augmentez le nombre de pas avant de juger l’éclairage.

```sh
./build/cpu/cyndl-bake --backend cpu --preset lite --steps 2 --batch 64 --spp 1 --output build/cpu/example.cyndl
```

## Intégration CMake

Placez les deux dossiers sources côte à côte, ajoutez CyNDL depuis votre projet parent et liez votre cible existante. Pour une application CPU seule, passez `CYNDL_ENABLE_VULKAN=OFF` à la configuration.

```cmake
add_subdirectory(CyNDL EXCLUDE_FROM_ALL)
target_link_libraries(renderer PRIVATE cyndl::core)
```

Pour l’apprentissage hors ligne, liez `cyndl::bake`. Pour Vulkan 1.3 ou ultérieur, liez `cyndl::vk`. Le moteur gère le périphérique, les tampons de commandes et la soumission. Placez Slang 2026.23.1 dans le PATH ou renseignez `CYNNL_SLANGC_PATH` avec le chemin du compilateur.

```sh
cmake -S . -B build/vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNDL_ENABLE_VULKAN=ON -DCYNNL_DIR=../CyNNL
cmake --build build/vk --target cyndl_vk --parallel 2
```

Le [prototype pour Cyveyl](integration/cyveyl/README.fr.md) utilise les sources de Cyveyl 2.7 et le paquet Cyprisme 0.9 pour calculer l’éclairage opaque.

Ouvrez [Documentation.html](Documentation/Documentation.html#/fr/overview) depuis la copie locale en conservant le dossier `DocData` à côté. GitHub affiche le code HTML. Le lecteur hors ligne comprend un [exemple C++](Documentation/Documentation.html#/fr/quickstart/example), un [guide Vulkan](Documentation/Documentation.html#/fr/vulkan/record) et une [comparaison interactive](Documentation/Documentation.html#/fr/overview/compare).

---

## Licence

CyNDL est distribuée sous [licence MIT](LICENSE).

| Composant | Licence et notices | Utilisation |
| --- | --- | --- |
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/e2d1a90b2505ab5409361ef04d010060493e0131/LICENSE) | Apprentissage et inférence |
| [Vulkan-Headers 1.4.350](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT](https://github.com/MrMybal/CyNNL/blob/e2d1a90b2505ab5409361ef04d010060493e0131/third_party/vulkan-headers/LICENSE.md) | En-têtes Vulkan facultatifs via CyNNL |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/MrMybal/CyNNL/blob/e2d1a90b2505ab5409361ef04d010060493e0131/third_party/volk/LICENSE.md) | Chargement Vulkan via CyNNL |
| [Slang 2026.23.1](https://github.com/shader-slang/slang) | [Apache-2.0 WITH LLVM-exception](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilation des shaders |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Génération et lecture du manuel |
| marked, PrismJS, esbuild | [Notices des composants](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Outillage documentaire et coloration syntaxique |

## Références

- [Temps du path tracer et de CyNDL](docs/comparaison-pt.csv) · [Configurations GPU](docs/benchmarks.csv)
- [Notes d’intégration en français](docs/implementation.fr.md)
- [Préréglage Jeu de RayXel](integration/game/CyNDL-Jeu.rxmod) · [Préréglage Reflets](integration/CyNDL-Reflets.rxmod) · Nécessite une version compatible de RayXel.
