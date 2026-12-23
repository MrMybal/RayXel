<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel hors ligne</a><br>
      <a href="https://github.com/MrMybal/CyNDOF">Dépôt GitHub</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CyNDOF</strong><br>Cy Neural Depth of Field
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.0</strong></a> · <strong>EXPÉRIMENTAL</strong></p>
      <sub>Sources · Windows x64</sub>
    </td>
  </tr>
</table>

<h1 align="center">CyNDOF — Cy Neural Depth of Field</h1>

CyNDOF est une bibliothèque C++20 pour intégrer la profondeur de champ à un moteur de rendu. Le filtre part d’une image HDR nette ou des tirages individuels de lentille d’un path tracer. Sur une même entrée, il permet de comparer un témoin analytique déterministe à un petit réseau CyNNL aux poids figés.

> **Expérimental · 0.1.0**
>
> Les modèles fournis ont été entraînés sur des scènes synthétiques à deux plans. Realtime manque le seuil de qualité. Le mode par tirage améliore les deux mesures sur ces scènes avec historique. Le filtre GPU autonome concorde avec le CPU sur deux cartes. Les intégrations aux moteurs restent à vérifier sur GPU. Voir les [notes de version et limites](VERSION.fr.md).

[![Trois recadrages du fil, des lumières HDR et du fond révélé, comparés sur cinq colonnes de rendus CPU et de références](results/crops.svg)](results/crops.svg)

La première ligne montre un fil net devant des lumières floues. La dernière montre le fond qui se découvre. La colonne RayXel reprend le filtre de référence sur CPU. Ouvrir [le comparateur](results/compare.html) localement pour déplacer la séparation, suivre le changement de point ou comparer les budgets de tirages.

## Choisir un mode

| Données disponibles | Mode | Poids |
|---|---|---|
| HDR linéaire net, profondeur axiale et mouvement facultatif | Neural Realtime | [8–16–16–3](models/rt.json) |
| Contributions de lentille individuelles à 1, 2 ou 4 tirages par pixel | Neural Path Tracing | [8–32–32–3](models/pt.json) |

Realtime estime la couverture et reprojette séparément le premier plan et le fond sur CPU. Le mode par tirage évalue chaque contribution avant une réduction symétrique. Une image défocalisée déjà accumulée ne permet pas de retrouver chaque rayon.

## Fonctionnalités

- Cercle de confusion signé en pixels, diaphragmes circulaires et polygonaux, rejet d’historique et correction de l’exposition.
- Repli analytique explicite, chargement strict des modèles et diagnostics par pixel.
- Laboratoire CPU de capture, rejeu, apprentissage miniature et comparaison. Module de calcul Vulkan 1.3 facultatif.

---

## Installation

Pour le **manuel**, télécharger ou cloner le dépôt puis ouvrir [Documentation/Documentation.html](Documentation/Documentation.html#/fr/overview) avec le dossier `DocData` à côté. Le lecteur CyDoc 0.2.0 fonctionne hors ligne. La visionneuse de fichiers de GitHub affiche le code HTML.

Pour la **bibliothèque**, prévoir un compilateur C++20, CMake 3.23 ou ultérieur, Ninja et les sources de CyNNL 0.4.x. Le cœur CPU fonctionne indépendamment des moteurs et des SDK graphiques. L’exemple utilise deux nouveaux dossiers voisins et fixe la révision CyNNL employée pour les poids.

```sh
git clone https://github.com/MrMybal/CyNNL.git
git -C CyNNL checkout --detach e2d1a90b2505ab5409361ef04d010060493e0131
git clone https://github.com/MrMybal/CyNDOF.git
cd CyNDOF
```

## Compiler et exécuter

Dans un terminal développeur Windows configuré, depuis la racine de CyNDOF, compiler le laboratoire CPU puis rejouer le modèle fourni sur un exemple généré.

```
cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNDOF_ENABLE_VULKAN=OFF -DCYNDOF_BUILD_TOOLS=ON -DCYNDOF_BUILD_TESTS=ON
cmake --build build/cpu --parallel 2
ctest --test-dir build/cpu -L cpu --output-on-failure --parallel 1
```

```
build/cpu/cyndof_lab.exe generate build/mini.cnf
build/cpu/cyndof_lab.exe replay build/mini.cnf models/pt.cnd
```

Vérifier la présence de `CyNNL FP32` dans le résultat du rejeu. Le laboratoire écrit `build/replay.ppm` et `build/replay.rgb32f`. Dans une application existante, utiliser `add_subdirectory` et lier `cyndof::core`. Définir `CYNNL_DIR` si la dépendance se trouve ailleurs. [Exemple d’intégration CPU](Documentation/Documentation.html#/fr/cpu/example).

<details>
<summary>Recréer la comparaison ou entraîner de nouveaux poids</summary>

Python 3.10 ou ultérieur assemble le comparateur local. Node.js vérifie ses commandes. Les deux utilisent leur bibliothèque standard.

```
build/cpu/cyndof_lab.exe compare
python tools/viewer.py
node tools/test-viewer.js
python tools/manifest.py
python tools/verify.py
```

Le script distingue les seuils de qualité de l’intégrité des fichiers. Pour reproduire l’apprentissage, sauvegarder d’abord les modèles et les CSV fournis. Exécuter `build/cpu/cyndof_lab.exe train rt` et `build/cpu/cyndof_lab.exe train pt`, puis reprendre les commandes de comparaison et de génération des manifestes.

</details>

<details>
<summary>Compiler le module Vulkan facultatif</summary>

Utiliser CyNNL avec Vulkan et rendre `slangc` accessible dans le chemin de recherche. Ces commandes compilent le module et `Resolve.spv` sans ouvrir de périphérique.

```
cmake -S . -B build/vk -G Ninja -DCMAKE_BUILD_TYPE=Release -DCYNDOF_ENABLE_VULKAN=ON -DCYNDOF_BUILD_TESTS=OFF -DCYNDOF_BUILD_TOOLS=OFF
cmake --build build/vk --target cyndof_vk --parallel 2
```

Configurer avec `-DCYNDOF_BUILD_TESTS=ON` pour comparer le shader au CPU sur un périphérique Vulkan. Le test est ignoré s’il n’y en a pas.

```
cmake -S . -B build/vk -DCYNDOF_BUILD_TESTS=ON
cmake --build build/vk --parallel 2
ctest --test-dir build/vk -L gpu --output-on-failure
```

L’hôte gère la synchronisation, les pipelines et le stockage. Voir [l’enregistrement Vulkan](Documentation/Documentation.html#/fr/vulkan/record).

</details>

---

## Licence

CyNDOF est distribué sous [licence MIT](LICENSE). Les composants tiers conservent leurs licences respectives.

| Bibliothèque et sources | Licence et texte | Utilisation |
|---|---|---|
| [CyNNL 0.4.0](https://github.com/MrMybal/CyNNL/tree/e2d1a90b2505ab5409361ef04d010060493e0131) | [MIT](https://github.com/MrMybal/CyNNL/blob/e2d1a90b2505ab5409361ef04d010060493e0131/LICENSE) | Inférence et apprentissage |
| [Vulkan-Headers](https://github.com/KhronosGroup/Vulkan-Headers) | [Apache-2.0 / MIT](https://github.com/KhronosGroup/Vulkan-Headers/blob/main/LICENSE.md) | En-têtes du module Vulkan facultatif |
| [volk](https://github.com/zeux/volk) | [MIT](https://github.com/zeux/volk/blob/master/LICENSE.md) | Chargement des fonctions Vulkan |
| [Slang](https://github.com/shader-slang/slang) | [MIT et notices](https://github.com/shader-slang/slang/blob/master/LICENSE) | Compilation des shaders |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) | [MIT](Documentation/DocData/assets/licenses/CyDoc.txt) | Génération du manuel et lecteur distribué |

## Références et liens

[Manuel hors ligne](Documentation/Documentation.html#/fr/overview) · [Mesures CPU](results/metrics.csv) · [Rapport de qualité](results/report.fr.md) · [Intégration des moteurs](Documentation/Documentation.html#/fr/hosts) · [Suivi des problèmes](https://github.com/MrMybal/CyNDOF/issues)
