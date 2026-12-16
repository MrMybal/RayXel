<table>
<tr>
<td width="32%"><a href="README.md">English</a> · Français<br><a href="docs/contrat.md">Contrat technique</a></td>
<td width="36%" align="center"><strong>CyNDOF</strong><br>Cy Neural Depth of Field</td>
<td width="32%" align="right"><a href="VERSION.fr.md">0.1.0</a> · Expérimental<br>Windows x64 · C++20</td>
</tr>
</table>

# CyNDOF

CyNDOF reconstruit la profondeur de champ en HDR linéaire. **Neural Realtime** reçoit une image nette, sa profondeur et son mouvement. **Neural Path Tracing** traite les contributions individuelles de la lentille à 1, 2 ou 4 tirages par pixel. Les deux modes comparent des noyaux locaux à l’aide de petits réseaux CyNNL à poids figés.

[Ouvrir le comparateur local](results/compare.html) · [Rapport et recadrages](results/report.fr.md) · [État des jalons](STATUS.md) · [RayXel](integration/rayxel/README.md) · [Cyveyl](integration/cyveyl/README.md)

**Limites de la version**  
Les poids d’essai sont entraînés sur deux plans synthétiques. Le modèle Realtime manque le seuil de qualité et dégrade la médiane temporelle. Le modèle par échantillon atteint les deux critères sur ce petit jeu avec historique. Le premier essai Vulkan a dépassé son délai. Aucun temps GPU ou résultat visuel RayXel n’est validé. Les modes restent facultatifs.

## Construire et tester sur CPU

La référence demande CMake 3.23 ou ultérieur, C++20 et les sources de CyNNL 0.4.x. Aucun moteur ni SDK GPU n’est requis. Le script local initialise Visual Studio 2022 Community et les outils de `../CyngineCore/Toolchains`. Versions testées avec clang-cl 23.1.7, CMake 4.5.1, Ninja 1.13.2 et CyNNL 0.4.0. Dans un terminal développeur déjà configuré, retirer le préfixe `tools/dev.cmd`. Conserver les apostrophes de l’argument `CYNNL_DIR` sous PowerShell.

```powershell
Set-Location -LiteralPath '.\vendor\cyndof'
tools/dev.cmd cmake -S . -B build/cpu -G Ninja -DCMAKE_BUILD_TYPE=Release '-DCYNNL_DIR=../CyNNL' -DCYNDOF_ENABLE_VULKAN=OFF -DCYNDOF_BUILD_TESTS=ON -DCYNDOF_BUILD_TOOLS=ON
tools/dev.cmd cmake --build build/cpu --parallel 2
tools/dev.cmd ctest --test-dir build/cpu -L cpu --output-on-failure --parallel 1
```

Le label `cpu` contient `optics` et `reconstruction`. Le second demande `CYNDOF_BUILD_TRAIN=ON`, valeur par défaut quand les outils sont demandés. Pour intégrer le cœur seul, ajouter le répertoire par `add_subdirectory` et lier `cyndof::core`. Les cibles facultatives sont `cyndof::train` et `cyndof::vk`. Une cible `cynnl::core` déjà définie est réutilisée.

## Reproduire sur le mini-lot

Depuis la racine, les deux commandes `train` remplacent les poids et leurs tableaux de validation. On peut les omettre pour tester les poids fournis. Le générateur écrit un exemple et mesure la convergence. L’entraînement recrée ses propres scènes en mémoire. Les trois dernières commandes empaquettent la vue interactive, contrôlent les sélections et recalculent les manifestes avec Python 3 et Node.js, sans paquet supplémentaire.

```powershell
build/cpu/cyndof_lab.exe generate build/mini.cnf
build/cpu/cyndof_lab.exe train rt
build/cpu/cyndof_lab.exe train pt
build/cpu/cyndof_lab.exe replay build/mini.cnf models/pt.cnd
build/cpu/cyndof_lab.exe compare
python tools/viewer.py
node tools/test-viewer.js
python tools/manifest.py
```

Le rejeu refuse une réduction brute incohérente. Il écrit `build/replay.rgb32f` et `build/replay.ppm`. Les tableaux et les vues sont sous `results/`. Les manifestes [Realtime](models/rt.json) et [PT](models/pt.json) donnent les empreintes, les graines et les scores. Le contrat décrit les cas de repli, les unités et les durées de vie.

## Compiler Vulkan sans lancer de rendu

CyNNL doit être configuré avec Vulkan. Le build vérifié compile Slang 2026.23.1 vers SPIR-V, sans créer de périphérique.

```powershell
tools/dev.cmd cmake -S . -B build/vk -G Ninja -DCMAKE_BUILD_TYPE=Release '-DCYNNL_DIR=../CyNNL' -DCYNDOF_ENABLE_VULKAN=ON -DCYNDOF_BUILD_TESTS=OFF -DCYNDOF_BUILD_TOOLS=OFF
tools/dev.cmd cmake --build build/vk --target cyndof_vk --parallel 2
```

La copie distribuée avec RayXel et ses poids sont sous [licence MIT](LICENSE). Les modèles se trouvent dans [models](../../models).
