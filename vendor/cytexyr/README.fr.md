<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel · Français</a><br>
      <a href="https://github.com/MrMybal/CyTexyr">Dépôt</a><br>
      <a href="https://github.com/MrMybal/CyTexyr/issues">Problèmes</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>Traitement et streaming de textures</strong><br>
      <sub>C++20 · Cyngine · .cytex 1.0</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.1.2</strong></a><br>Distribution des sources</p>
      <p><sub>Windows x64<br>Compilation croisée Android ARM64</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CyTexyr</h1>

Bibliothèque de textures C++20 autonome de l'écosystème Cyngine (MIT) : lecture/écriture
d'images, colorimétrie stricte, mipmaps professionnelles, compression GPU par blocs déterministe,
conteneur de streaming `.cytex`, streaming de mips et Sparse Virtual Texturing. Aucune dépendance
GPU (pas d'en-tête Vulkan, DX12, Metal ni GL) : CyTexyr produit et consomme des octets prêts à
l'upload. Elle s'adresse aux développeurs de moteurs, outils d'assets, éditeurs de
matériaux et visionneuses. Le moteur crée les ressources GPU, transfère les données
et produit le feedback.

> **0.1.2 · Distribution des sources**
>
> Le format `.cytex` est en version 1.0. Consultez les [changements et limites](VERSION.fr.md)
> et signalez les problèmes reproductibles dans le [suivi des problèmes](https://github.com/MrMybal/CyTexyr/issues).
> Linux x64 est validé (Clang 23.1.7) ; les presets macOS sont fournis, et les builds
> macOS et l'exécution ARM64 restent à valider sur cible.

Le [manuel anglais et français](Documentation/Documentation.html#/fr/overview) contient
guides, dépannage et contrats d'API publique. Après clonage ou téléchargement du dépôt,
ouvrez `Documentation/Documentation.html` directement dans un navigateur. Gardez son
dossier complet ; sa lecture ne demande ni serveur ni Node.js. La vue GitHub n'exécute pas le HTML.

[English version](README.md) · [Architecture](docs/Architecture.md) ·
[Format binaire](docs/BinaryFormat.md) · [Couleur & mipmaps](docs/ColorAndMipmaps.md) ·
[Compression par blocs](docs/BlockCompression.md) · [SVT](docs/VirtualTexturingSvt.md) ·
[Validation](docs/Validation.md) · [Handoff consommateurs](docs/ConsumerHandoff.md) ·
[Licences](docs/Licensing.md)

## Fonctionnalités

* **Lecture / écriture** : PNG, JPG, TGA, BMP, HDR Radiance, OpenEXR (half / float), DDS (DX10 +
  legacy), KTX2 (DFD + clés/valeurs), `.cytex` ; 2D, cubemaps, tableaux 2D / cube, volumes 3D,
  chaînes de mips complètes.
* **Couleur** : sRGB, Rec.709 linéaire, ACEScg, Rec.2020, Display P3 (matrices adaptées Bradford),
  fonctions de transfert SIMD (scalar / SSE2 / AVX2 / AVX-512 / NEON / SVE, dispatch runtime,
  bit-identiques au scalaire), channel packing (ORM), swizzle, alpha prémultiplié, HDRI
  équirectangulaire <-> cubemap.
* **Mipmaps en lumière linéaire** : Box, Triangle, Kaiser, Lanczos3 (toute taille),
  renormalisation des normal maps, **anti-aliasing de rugosité Toksvig**, **préservation de la
  couverture alpha-test**, correction des coutures de cubemaps, mips 3D et tableaux.
* **Encodage GPU** (multi-thread, `1 thread == N threads` au bit près) : BC1, BC3, BC4, BC5, BC6H
  (encodeur maison, UF16 / SF16), BC7, ASTC 4x4..8x8 LDR / HDR (opt-in).
* **`.cytex`** : en-tête 64 octets (`CYTEXYR\x01`), MipTail contigu toujours résident, mips
  alignés 4 Kio lisibles par plage, tuiles SVT 128 / 256 + bordures 4 / 8 texels, hash XXH64,
  interface `ITileCompressor` pour `CyFold::Texture`.
* **Runtime** : `CytexReader`, `Ktx2DdsReader`, `MipStreamer` (résidence sous budget),
  `SvtPageTable` (feedback GPU, cache physique LRU, page table) et `CyTexyrShared.slang` pour Cyveyl.

---

## Installation et compilation des sources

Prérequis : CMake 3.24+ et compilateur C++20. Les presets Windows utilisent Visual
Studio 2022 avec les outils C++ ; les presets portables utilisent Ninja et GCC/Clang.
Python 3 sert aux scripts facultatifs.

```sh
git clone https://github.com/MrMybal/CyTexyr.git
cd CyTexyr
cmake --preset windows-x64-tests        # ou : portable-tests (Ninja, Linux/macOS)
cmake --build --preset windows-x64-tests
ctest --preset windows-x64-tests
cmake --install build/windows-x64-tests --config Release --prefix build/install
```

Options : `CYTEXYR_BUILD_TESTS`, `CYTEXYR_BUILD_CLI` (ON), `CYTEXYR_BUILD_EXAMPLES`,
`CYTEXYR_BUILD_MEASUREMENTS`, `CYTEXYR_ENABLE_SIMD` (ON), `CYTEXYR_ENABLE_AVX512` (ON),
`CYTEXYR_ENABLE_SVE` (ON), `CYTEXYR_ENABLE_ASTC` (OFF, astc-encoder Apache-2.0),
`CYTEXYR_SANITIZE_ADDRESS` (OFF). Scripts : `scripts/build.py`, `scripts/validate.py`,
`scripts/verify_simd.py`, `scripts/build_android.py`. Les dépendances d'images/encodeurs sont
vendoriées dans `third_party/` (SHA-256 dans `third_party/manifest.json`) ; le build par défaut ne télécharge rien.

Profilage optionnel : configurez avec `-DCYTEXYR_TRACE=ON`, puis lancez
`cytexyr_cli cook input.png output.cytex --trace capture.cytrace`. Le build réutilise une cible
ou un paquet CyInsightLib commun, sinon récupère sa révision épinglée depuis le dépôt privé.
L'application possède la session ; seul CyTexyr est instrumenté. OFF retire la dépendance au
runtime. Consultez le [profilage](Documentation/Documentation.html#/fr/tracing).

Pour les builds portables, installez depuis `build/portable-tests`. CMake installe les
bibliothèques, en-têtes, CLI, shaders, notices et le manuel HTML complet lorsqu'il est présent.
Consultez les [détails de compilation](Documentation/Documentation.html#/fr/installation).

## Utilisation

Donnez le préfixe d'installation à `CMAKE_PREFIX_PATH`. Liez seulement Runtime dans
un jeu consommant les textures préparées ; utilisez la cible complète dans les outils d'import.

```cmake
find_package(CyTexyr 0.1 CONFIG REQUIRED)
target_link_libraries(jeu PRIVATE CyTexyr::Runtime)      # lecture des textures cuites uniquement
target_link_libraries(outils PRIVATE CyTexyr::CyTexyr)   # + ImageIo + Cook
# Slang : -I ${CyTexyr_SHARED_HEADERS_DIR}, ${CyTexyr_SHADERS_DIR}/cytexyr/CyTexyrShared.slang
```

```cpp
#include <cytexyr/CyTexyr.h>

cytexyr::Status cookAlbedo() {
    cytexyr::Image source;
    CYTEXYR_RETURN_IF_ERROR(cytexyr::loadImage("rock_albedo.png", source));
    cytexyr::TexCookSettings settings; // PC : BC7 sRGB, mips Kaiser
    std::vector<std::uint8_t> bytes;
    CYTEXYR_RETURN_IF_ERROR(cytexyr::cookToCytex(source, settings, bytes));
    return cytexyr::writeFileBytes("rock_albedo.cytex", bytes);
}
```

```sh
cytexyr_cli cook rock_normal.png rock_normal.cytex --usage normal        # BC5
cytexyr_cli hdri-to-cubemap sky.exr sky.cytex --size 512                 # cubemap BC6H
cytexyr_cli cook terrain.png terrain.cytex --svt 128 --svt-border 4       # tuiles SVT
cytexyr_cli inspect terrain.cytex
```

## État

Version 0.1.2 (`.cytex` 1.0). Validée sur Windows x64 (MSVC 19.44, Release et Debug, builds scalaire
et SIMD, hôte AVX-512 ; Clang 23.1.7 `clang-cl`, avertissements en erreurs), sur Linux x64 (Ubuntu
24.04 sous WSL, Clang 23.1.7) et compilée pour Android ARM64 (clang NDK 27, NEON + SVE). Les builds
macOS passent par les presets `portable*` mais n'ont pas été exécutés sur cette machine. Voir
[docs/Validation.md](docs/Validation.md).

---

## Licence

CyTexyr utilise la [licence MIT](LICENSE), Copyright (c) 2026 MrMybal CyberAlien.
Conservez les [notices tierces complètes](third_party/licenses/) lors de la redistribution
des composants correspondants. Runtime ne lie aucun composant C++ vendorié. Ce tableau
est un index et ne remplace pas les textes complets des licences.

| Bibliothèque · source | Licence · conditions | Utilisation / périmètre |
| --- | --- | --- |
| [stb](https://github.com/nothings/stb) | [MIT ou domaine public](third_party/licenses/stb.LICENSE.txt) | ImageIo : codecs d'images |
| [tinyexr](https://github.com/syoyo/tinyexr) | [BSD-3-Clause + notice OpenEXR](third_party/licenses/tinyexr.LICENSE.txt) | ImageIo : EXR |
| [miniz](https://github.com/richgel999/miniz) | [MIT](third_party/licenses/miniz.LICENSE.txt) | ImageIo : deflate |
| [bc7enc_rdo](https://github.com/richgel999/bc7enc_rdo) | [MIT ou Unlicense](third_party/licenses/bc7enc_rdo.LICENSE.txt) pour les fichiers retenus | Cook : BC1/3/4/5/7 |
| [bcdec](https://github.com/iOrange/bcdec) | [MIT ou Unlicense](third_party/licenses/bcdec.LICENSE.txt) | Cook : décodage de blocs |
| [astc-encoder](https://github.com/ARM-software/astc-encoder) | [Apache-2.0](third_party/licenses/astcenc.LICENSE.txt) | Cook : ASTC optionnel |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/licenses/CyDoc.LICENSE.txt) | Manuel HTML ; générateur réservé au build de documentation |
| [CyInsightLib 0.1.1](https://github.com/MrMybal/CyInsightLib) (privé) | [MIT](Documentation/DocData/assets/licenses/CyInsightLib.LICENSE.txt) | Runtime partagé de profilage optionnel, seulement avec `CYTEXYR_TRACE=ON` |

## Références

- [Manuel · Français](Documentation/Documentation.html#/fr/overview) · [English](Documentation/Documentation.html#/en/overview)
- [Notes de version](VERSION.fr.md) · [Licences](docs/Licensing.md)
- [Dépôt](https://github.com/MrMybal/CyTexyr) · [Problèmes](https://github.com/MrMybal/CyTexyr/issues)
- [Sources du manuel et chaîne CyDoc 0.2.0](.CyDocBuild/README.md)
