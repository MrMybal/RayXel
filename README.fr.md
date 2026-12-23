<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel</a><br>
      <a href="https://github.com/MrMybal/RayXel">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>RayXel</strong><br>
      <sub>Vulkan · C++20 · Slang</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence du moteur</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Versions</sub><br><a href="VERSION.fr.md"><strong>Moteur 0.1.0</strong><br>Plugins 0.3.0</a></p>
      <p><a href="https://github.com/MrMybal/RayXel/archive/refs/heads/main.zip"><strong>Sources ZIP</strong></a><br><sub>Windows x64</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">RayXel</h1>

RayXel est un moteur de rendu Windows qui permet de comparer le path tracing progressif, ReSTIR et l’éclairage neuronal dans une même scène. Déplacez la caméra, séparez la vue pour examiner la reconstruction, puis enregistrez un OpenEXR multicouche. Vous pouvez aussi rendre une caméra Blender ou prévisualiser un niveau dans l’éditeur Unreal.

[![Studio Jade rendu avec RayXel, sphères de verre, de métal et de céramique](Documentation/DocData/assets/jade.png)](Documentation/DocData/assets/jade.png)

## Choisir un mode de travail

| Objectif | Point de départ après compilation | Essai conseillé |
| --- | --- | --- |
| Finaliser une image fixe | `RayXel-Studios.cmd` | Comparez une image progressive Wavefront avant et après Open Image Denoise. |
| Explorer la scène | `RayXel-Live.cmd` | Alternez ReSTIR DI/GI et ReSTIR PT. Appuyez sur **Tab** pour comparer le brut et la reconstruction. |
| Régler l’éclairage neuronal | `RayXel-CyNDL-Jeu.cmd` | Changez le budget des sondes puis appuyez sur **8** pour le diffus, **9** pour les reflets ou **1** pour le résultat combiné. |
| Comparer les optiques | **Préréglages → CyNDOF-RT** ou **CyNDOF-PT** | Passez d’un sujet à l’autre. Utilisez **CyNDOF / diagnostic → Avant / après** pour examiner la reconstruction expérimentale. |

Le menu **Rendu** choisit la méthode de calcul de la lumière. **Préréglages** charge les réglages par défaut et des [configurations modifiables](mods) avec les caches neuronaux, le débruitage CyNKP, le renforcement des détails Cy3DGNE ou l’interpolation CyNFI. Les modules disponibles dépendent du pipeline.

[![Profondeur de champ de la scène Focus avec un pion net au premier plan](Documentation/DocData/assets/focus.png)](Documentation/DocData/assets/focus.png)

---

## Installation

L’archive des sources contient les shaders, les poids des modèles et les bibliothèques OIDN pour Windows. Utilisez Windows x64, un GPU Vulkan 1.3 compatible avec les requêtes de rayons, les outils C++ x64 de Visual Studio et le SDK Windows. Ajoutez CMake 3.25+, Ninja, LLVM (`clang-cl` et `lld-link`) et Slang (`slangc`) au PATH. Depuis la racine du projet, exécutez ces commandes dans PowerShell.

```powershell
.\scripts\build.ps1 -Test
.\RayXel-Studios.cmd
```

Faites glisser la souris avec le bouton gauche pour tourner. Utilisez la molette pour zoomer, **Page haut / Page bas** pour changer de scène et **Début** pour rétablir le cadrage. **F11** affiche le temps par image et les FPS. **S** remplace les fichiers `rayxel_capture.exr`, `.hdr` et `.ppm` dans le dossier de travail.

## Rendre sans fenêtre

```powershell
.\build\win64-clang-release\rayxel_cli.exe --scene showcase --preset balanced --width 512 --height 512 --spp 128 --no-hdr --no-ppm --png build/preview.png --exr build/shot.exr
```

## Manuel et intégrations

Conservez le dossier `Documentation` complet. Ouvrez [Documentation.html](Documentation/Documentation.html#/fr/overview) localement dans un navigateur. **F12** dans la visionneuse ouvre la version française. Changez de langue dans le lecteur et utilisez **Ctrl+K** pour rechercher une commande.

- [Blender 4.3+](Documentation/Documentation.html#/fr/blender) et [Unreal Engine 5.5+](Documentation/Documentation.html#/fr/unreal) utilisent un processus Vulkan distinct. Le [guide des plugins](plugins/README.md) détaille la création des ZIP locaux.
- [API C](include/rayxel/c_api.h) · [Réglages de rendu](include/rayxel/render/RenderMode.h) · [Versions et limites](VERSION.fr.md)

---

## Licence

Le moteur RayXel et l’intégration à l’éditeur Unreal sont sous [licence MIT](LICENSE). L’extension Blender exécute le moteur dans un processus distinct. Ses scripts et les bibliothèques intégrées conservent leurs propres licences.

| Composant | Licence et notices | Utilisation |
| --- | --- | --- |
| [RayXel](include/rayxel) · [Unreal](plugins/unreal) | [MIT](LICENSE) | Moteur, outils et panneau de l’éditeur |
| [Blender](plugins/blender/rayxel) | [GPL-3.0-or-later](plugins/blender/rayxel/LICENSE.txt) | Extension Python |
| [Bibliothèques Cy](vendor) · [CyNDOF](vendor/cyndof/LICENSE) | MIT · fichiers LICENSE individuels | Rendu, modèles neuronaux et reconstruction |
| [Open Image Denoise 2.5.1](vendor/oidn/doc) | [Apache-2.0](vendor/oidn/doc/LICENSE.txt) · [notices incluses](vendor/oidn/doc/third-party-programs.txt) · [DPC++](vendor/oidn/doc/third-party-programs-DPCPP.txt) · [oneTBB](vendor/oidn/doc/third-party-programs-oneTBB.txt) | Débruitage final |
| Vulkan Headers · volk · VMA | [Apache-2.0 / MIT](vendor/third_party/licenses/vulkan-headers.LICENSE.md) · [MIT](vendor/third_party/licenses/volk.LICENSE.md) · [MIT](vendor/third_party/licenses/vma.LICENSE.txt) | Interface GPU, chargement et mémoire |
| tinyexr · miniz · stb · bcdec · bc7enc_rdo · astcenc | [BSD-3-Clause, MIT, Unlicense, Apache-2.0 et exceptions par fichier](vendor/cytexyr/third_party/licenses) | Images et codecs de textures |
| Slang · doctest | [Apache-2.0 WITH LLVM-exception](vendor/cynrc/licenses/Slang-LICENSE.txt) · [MIT](vendor/cynnl/third_party/doctest/LICENSE.txt) | Compilateur de shaders et tests |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) · marked · Prism · esbuild | [MIT](Documentation/DocData/assets/licenses) | Manuel, lecteur et outils de génération |
