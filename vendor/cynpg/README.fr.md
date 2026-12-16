<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel (ouvrir localement)</a><br>
      <a href="https://github.com/MrMybal/CyNPG">Dépôt</a><br><br>
      <sub>README</sub><br><a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle"><strong>CyNPG</strong><br>Cy Neural Path Guiding</td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.2.0</strong></a><br>Distribution des sources</p>
      <p><a href="https://github.com/MrMybal/CyNPG/archive/refs/heads/main.zip">Télécharger les sources</a><br><sub>C++20 · Slang · Vulkan 1.3</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyNPG — Cy Neural Path Guiding</h1>

CyNPG est une bibliothèque C++20 et Slang indépendante du moteur pour le guidage neuronal online des chemins. Elle décode les prédictions CyNNL en mélanges sphériques von Mises–Fisher et les combine à un BSDF analytique par MIS défensif à un échantillon. Elle s’adresse aux développeurs qui intègrent le guidage à un path tracer.

> **0.2.0 · Distribution des sources**
>
> Compilez les sources et choisissez un backend pour votre matériel. Consultez les [notes de version et limites](VERSION.fr.md). Aucun statut stable, alpha ou bêta n’a été établi. CyNNL 0.4 et le lecteur CyDoc 0.2.0 sont des composants distincts.

[![Référence indépendante, BSDF et CyNPG dans la scène de porte indirecte](assets/screenshots/door-comparison-fr.png)](assets/screenshots/door-comparison-fr.png)

## Utiliser CyNPG dans un moteur

L’hôte fournit les requêtes de scène, son BSDF et la radiance incidente renvoyée par les rayons tracés. CyNPG interroge une proposition apprise puis l’entraîne sur ces observations après la frame. Utilisez toujours la PDF génératrice complète du mélange dans le throughput de rendu ; les clamps d’apprentissage affectent uniquement la proposition.

- **CPU :** `CpuNpgSession`, mathématiques vMF stables, dérivées KL analytiques et référence sans GPU.
- **Vulkan :** `VkNpgSession` enregistre du travail direct ou à compteur GPU dans les commandes de l’hôte, sur le `cynnl::vk::VkContext` partagé de l’hôte. L’hôte possède périphérique, file et fences ; envois, récupérations, remises à zéro et lecture de l’état d’entraînement ont des formes `record…` avec une zone de transfert fournie par l’hôte, et `setWeightsFrozen` / `recordReset(seed)` donnent des images reproductibles.
- **Slang :** `import cynpg;` fournit échantillonnage/PDF/MIS et requêtes de guidage inline sur le réseau EMA courant, par tampons liés ou par une seule adresse de périphérique (`cynpgGuideInline`) ; `import cynpg_coopvec;` en est la variante à vecteurs coopératifs, avec les mêmes fonctions.
- **Implémentation neuronale :** CyNNL 0.4 fournit encodages, inférence MLP fusionnée, entraînement en deux temps (gradient KL externe), Adam et EMA. Les capacités d’inférence et d’entraînement sont distinctes.
- **Scène de porte :** deux pièces analytiques, ouverture indirecte, géométrie mobile, exports PPM et timestamps GPU.

| Preset | Encodage | MLP caché | Lobes |
|---|---|---|---|
| Lite | HashGrid 6×2, 2^13 ; TriangleWave en option | 2×32 | 4 |
| Balanced | HashGrid 8×2, 2^14 + SH2 | 2×64 | 4 |
| Ultra | HashGrid 10×2, 2^15 + SH2 | 3×64 | 8 |

Le [manuel anglais/français](Documentation/Documentation.html#/fr/overview) couvre intégration CPU, durée de vie/synchronisation Vulkan, interfaces publiques des shaders, contrat de l’estimateur et entraînement online. Clonez ou téléchargez le dépôt puis ouvrez `Documentation/Documentation.html` ; la visionneuse de fichiers GitHub n’exécute pas ce lecteur hors ligne.

---

## Installation

Prévoyez un compilateur C++20, CMake 3.24+ (3.25+ pour les presets) et Ninja. Sous Windows, utilisez un terminal développeur Visual Studio x64. La compilation CPU ne nécessite ni Vulkan ni Slang. Vulkan demande un périphérique 1.3 avec les fonctionnalités du backend CyNNL retenu.

### Récupérer les sources

Gardez CyNNL à côté de CyNPG, ou passez `-DCYNNL_DIR=/path/to/CyNNL` :

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout e2d1a90b2505ab5409361ef04d010060493e0131
git clone https://github.com/MrMybal/CyNPG.git
cd CyNPG
```

### Compiler en CPU

```sh
cmake --preset cpu-release
cmake --build --preset cpu-release
ctest --preset cpu-release
```

Une configuration headless explicite accepte `-DCYNPG_ENABLE_VULKAN=OFF`.

<details>
<summary>Compilation Vulkan et intégration CMake</summary>

```sh
cmake --preset vk-release
cmake --build --preset vk-release
ctest --preset vk-release
```

CyNNL utilise un compilateur installé ou récupère sa distribution Slang fixée. Passez `-DCYNNL_SLANGC_PATH=/path/to/slangc` pour en choisir un. La première configuration Vulkan nécessite normalement le réseau. `-DCYNPG_EMBED_SPIRV=OFF` construit `cynpg_vk` sans SPIR-V embarqué : l’hôte fournit les programmes (`cynpg::vk::SpirvLibrary`, écrits dans `build/.../spirv/`) ; voir le [manifeste de construction](docs/BuildManifest.md), qui liste aussi ce dont un moteur compilant lui-même les sources a besoin (`CYNPG_CYNGINE_STRICT`, `CYNPG_CYNGINE_TIER`, `scripts/validate_cyngine.py`).

```cmake
set(CYNNL_DIR "/path/to/CyNNL" CACHE PATH "")
set(CYNPG_ENABLE_VULKAN OFF CACHE BOOL "")
add_subdirectory(external/CyNPG)
target_link_libraries(renderer PRIVATE cynpg::core)
# Activer Vulkan et lier cynpg::vk pour enregistrer les commandes GPU.
```

Ou installez CyNPG (le CyNNL de `CYNNL_DIR` est installé dans le même préfixe) et importez le paquet :

```sh
cmake --install build/vk-release --prefix /opt/cyngine
```

```cmake
find_package(CyNPG 0.2 CONFIG REQUIRED)   # trouve lui-même CyNNL 0.4
target_link_libraries(renderer PRIVATE cynpg::vk)
# Shaders important cynpg : cynnl_add_slang_shader(... INCLUDE_DIRS "${CYNPG_PUBLIC_SLANG_DIR}")
```

</details>

## Lancer le benchmark

```sh
cynpg-bench --size 64 --gt-spp 1024 --frames 45 --dump-images output/cpu
cynpg-bench --vulkan --size 256 --gt-spp 1024 --frames 45 --alpha .75 --train-batch 32768 --train-steps 2 --dump-images output/gpu
cynpg-bench --vulkan --throughput --dump-images output/timing
```

`CYNPG_VK_DEVICE=NVIDIA` ou `AMD` sélectionne un périphérique dans les tests/benchmarks. Le [guide du benchmark](Documentation/Documentation.html#/fr/benchmarks) explique noms d’images, colonnes de temps et modes supplémentaires.

## Limites d’intégration

L’inférence CoopVec accepte jusqu’à 64 sorties : les 32/48 sorties de CyNPG peuvent utiliser CoopVec si le matériel le permet ; inspectez le backend actif. Le FP16 inline consomme beaucoup de registres/pile par rayon et les fortes charges d’un GPU intégré peuvent dépasser le budget temps réel. Un shader qui importe `cynpg_coopvec` pèse environ 7 Mo de SPIR-V ; sans cache, le pilote met plusieurs minutes à le compiler : gardez un cache de pipelines d’une exécution à l’autre.

Les presets guident la radiance ; la rugosité reste réservée. Avec CyNNL, un pas d’entraînement de compte nul (ou non fini) est sauté sur GPU : poids, Adam, EMA et compteurs de pas ne bougent pas. Traitez les événements BSDF delta hors de l’API à densités continues. Consultez les [notes de version](VERSION.fr.md) et le [contrat d’échantillonnage](Documentation/Documentation.html#/fr/sampling/mis).

---

## Licence

CyNPG utilise la [licence MIT](LICENSE). Conservez les notices tierces applicables en distribuant les dépendances ou le dossier `Documentation/` complet.

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
|---|---|---|
| [CyNNL 0.4](https://github.com/MrMybal/CyNNL) | [MIT](https://github.com/MrMybal/CyNNL/blob/main/LICENSE) | Runtime neuronal externe ; CPU et GPU optionnel |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/zeux/volk/blob/master/LICENSE.md) | Chargeur Vulkan optionnel via CyNNL |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Notices MIT / Apache-2.0](https://github.com/KhronosGroup/Vulkan-Headers/tree/v1.4.309/LICENSES) | En-têtes optionnels ; choix MIT disponible |
| [Slang](https://github.com/shader-slang/slang) | [MIT et notices des composants](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilateur de génération, non lié à CyNPG |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Génération documentaire et lecteur distribué |
| marked, Prism, esbuild | [Notices MIT](Documentation/DocData/assets/licenses/THIRD-PARTY.txt) | Compilation, coloration et assemblage documentaires |

Le runtime de la bibliothèque ne dépend ni de Node.js, ni de Python, PyTorch ou CUDA. Node.js 22+ sert uniquement à régénérer le manuel. Les [notices tierces](THIRD_PARTY.md) détaillent le périmètre de distribution.

## Références et liens

- [Manuel — ouvrir le lecteur téléchargé](Documentation/Documentation.html#/fr/overview)
- [Notes de version](VERSION.fr.md)
- [Dépôt des sources](https://github.com/MrMybal/CyNPG)
- [Suivi des problèmes](https://github.com/MrMybal/CyNPG/issues)
- [Neural Parametric Mixtures for Path Guiding — Dong, Wang et Li](https://neuropara.github.io/)
- [Échantillonnage vMF stable — Jakob](https://www.mitsuba-renderer.org/~wenzel/files/vmf.pdf)
