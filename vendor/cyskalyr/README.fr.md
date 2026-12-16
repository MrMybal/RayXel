<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel HTML local</a><br>
      <a href="https://github.com/MrMybal/CySkalyr">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CySkalyr</strong>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.md"><strong>0.12.0</strong></a><br><strong>DISTRIBUTION SOURCE</strong></p>
    </td>
  </tr>
</table>

<h1 align="center">CySkalyr</h1>

Bibliothèque mathématique SIMD 3D/4D en C++20 pour les développeurs de moteurs de
l’écosystème **Cyngine**. Construite sur [CySokl](https://github.com/MrMybal/CySokl), elle fournit
les types, conversions et calculs reproductibles partagés entre les modules du moteur.

> **0.12.0 · Distribution des sources**
>
> Cette version ajoute des vecteurs qui calculent dans les registres SIMD (`Vec3A`, `Vec3Wide`,
> `Mat3Wide`). Aucun résultat de la version 0.11 ne change : consultez l’[historique (anglais)](VERSION.md)
> avant une mise à jour. Le projet ne déclare pas de niveau de maturité Alpha, Beta ou Stable.

## Utiliser CySkalyr

Conservez les positions mondiales en f64, calculez le rendu en f32 relatif à la caméra et
appliquez les mêmes conventions dans chaque système. Les calculs exacts sont reproductibles ;
les variantes rapides sont demandées explicitement par l’appelant.

```cpp
#include <cyskalyr/CySkalyr.h>

int main() {
    using namespace cyskalyr;
    static_assert(cross(Vec3::forward(), Vec3::right()) == Vec3::up());
    const Quat yaw = toQuat(Rotator::fromDegrees(0.0f, 90.0f, 0.0f));
    const Vec3 direction = rotate(yaw, Vec3::forward());
    return nearlyEqual(direction, Vec3::right(), 1.0e-6f, 0.0f) ? 0 : 1;
}
```

Un lacet positif tourne l’avant vers la droite. Le [manuel français](Documentation/Documentation.html#/fr/overview)
explique l’intégration, les poses, la géométrie, les tableaux SIMD et les grands mondes.

## Fonctionnalités

- **Convention fixe** : main gauche, Z vers le haut, +X avant, +Y droite, 1 unité = 1 cm ;
  vecteurs colonnes et profondeur inversée.
- **Calcul exact par défaut** : mêmes bits sur les chemins scalaires et SIMD sous les règles
  flottantes strictes ; signe et charge utile des NaN exclus. `fast::` et FMA restent explicites.
- **Deux étages SIMD** : types inline SSE2/NEON et noyaux par lots sélectionnés à l’exécution
  sur SSE2, SSE4.2, AVX2, AVX-512 ou NEON.
- **Intégration légère** : ni allocation, ni exception, ni RTTI dans les calculs normaux ;
  CySokl est la seule dépendance C++ requise. Le traçage CyInsightLib est optionnel.

| Module | Contenu |
|---|---|
| `core/` | scalaires, angles, comparaisons en ulps, `sin` `cos` `tan` `asin` `acos` `atan` `atan2` `exp` `exp2` `log` `log2` `log10` `log1p` `pow` `sqrt` `cbrt` `tanh` déterministes, `ldexp` / `frexp` exacts ; `cyskalyr::fast::` pour les versions de la plateforme, plus rapides et non spécifiées |
| `simd/` | `Float4`, `Mask4` : SSE2, NEON ou scalaire, mêmes résultats |
| `linear/` | `Vec2/3/4`, `IVec2/3/4`, `Quat`, `Mat3`, `Mat4`, `Mat3x4`, `Transform`, `RigidTransform` (sans échelle), `Rotator` et leurs homologues f64 ; décomposition de matrice, swing-twist, vecteurs de rotation, intégration d'une vitesse angulaire, quaternions duaux |
| `conventions/` | matrices de vue, projections à profondeur inversée, pixels et rayons de picking, conversions vers les repères glTF / Unity / Blender / Unreal |
| `geom/` | `Aabb`, `Sphere`, `Plane`, `Ray`, `Segment`, `Triangle`, `Capsule`, `Obb`, `Frustum`, lancers de rayon (aussi avec un rayon préparé pour de nombreuses boîtes), points les plus proches, balayages de sphère / capsule / boîte, cône de normales d'un meshlet |
| `lwc/` | monde f64 vers caméra f32, bornes conservatrices, origine flottante, coordonnées de secteur 64 bits, `WorldRigidTransform` (la pose d'un corps rigide : position f64, rotation f32) |
| `batch/` | noyaux sur tableaux (transformations, produits de matrices, positions relatives à la caméra, culling par frustum avec ou sans cône de normales, bornes d'un nuage de points, un rayon ou une boîte contre de nombreuses boîtes) avec dispatch à l'exécution ; multiplication-addition fusionnée sur demande, appel par appel |
| `random/` | lois uniforme, normale, exponentielle, directions, rotations, points dans des formes, mélange, tirage pondéré ; hachage de compteur sans état (identique dans un shader), Halton |
| `extra/` | `Color` / `Color8` (sRGB exact), flottants `Half`, fonctions d'accélération et splines |

---

## Installation

La distribution présente fournit les sources. Compilez la bibliothèque puis liez la cible
CMake installée. Les plateformes déjà validées par le projet sont Windows x64 (MSVC, clang-cl),
Linux x64 (GCC, Clang) et un appareil Android ARM64. macOS n’a pas été compilé ; Windows ARM64
n’a subi que des vérifications syntaxiques.

Après récupération du dépôt, ouvrez `Documentation/Documentation.html` dans un navigateur.
Conservez tout le dossier `Documentation/` : aucun serveur ni Node.js n’est requis pour lire.
GitHub affiche le fichier HTML comme un fichier source ; le lecteur s’ouvre depuis la copie locale.

## Sources, compilation et bibliothèques nécessaires

Prérequis : compilateur **C++20**, **CMake 3.24+**, **Python 3.10+** pour les scripts et
[CySokl 0.3.1+](https://github.com/MrMybal/CySokl). Ninja est utilisé lorsqu’il est disponible.

```sh
git clone https://github.com/MrMybal/CySokl.git
git clone https://github.com/MrMybal/CySkalyr.git
cd CySkalyr
python scripts/build.py --install-prefix build/install
```

Le script trouve CySokl dans le dépôt voisin ou construit une variante compatible dans
`build/deps/` de CySkalyr. Il compile en Release et lance les tests avant l’installation.
Pour un paquet CySokl existant, précisez `--cysokl-prefix`.

Dans votre application, ajoutez les deux préfixes à `CMAKE_PREFIX_PATH`, puis :

```cmake
find_package(CySkalyr 0.12 CONFIG REQUIRED)
target_link_libraries(app PRIVATE CySkalyr::CySkalyr)
```

<details>
<summary>Variantes de compilation et options</summary>

```sh
python scripts/build.py --shared --install-prefix build/install-shared
python scripts/build.py --config Debug
python scripts/validate.py --wsl --no-publish
python scripts/build_android.py --run-tests
```

Le partagé exige CySokl partagé. La validation WSL nécessite les compilateurs Linux ; les tests
Android nécessitent le NDK et un appareil connecté. Options CMake : `CYSKALYR_BUILD_TESTS`,
`CYSKALYR_BUILD_EXAMPLES`, `CYSKALYR_BUILD_MEASUREMENTS`, `CYSKALYR_BUILD_SHARED`,
`CYSKALYR_SANITIZE_ADDRESS`, `CYSKALYR_SANITIZE_THREAD`, `CYSKALYR_WARNINGS_AS_ERRORS`,
`CYSKALYR_SIMD_FORCE_SCALAR`, `CYSKALYR_PROPAGATE_FP_CONTRACT`, `CYSKALYR_INSTALL`,
`CYSKALYR_TRACE`, `CYSKALYR_TRACE_FETCH`.

Conservez les options flottantes strictes propagées par la cible ; évitez fast-math et la
contraction implicite des multiplications-additions pour les résultats reproductibles.

</details>

---

## Déboguer avec CyInsightLib

```sh
python scripts/build.py --trace --build-dir build/trace --install-prefix build/install-trace
```

Le traçage est désactivé par défaut. ON réutilise un runtime partagé CyInsightLib commun,
recherche un paquet 0.1.1 installé ou récupère la révision d’intégration figée. Utilisez
`--cyinsight-prefix <préfixe> --no-trace-fetch` pour un SDK installé hors ligne, ou
`--cyinsight-source <sources>` pour des sources locales. L’application possède la session ;
CySkalyr émet les portées des opérations par lots et leur nombre d’éléments. Lancez
`cyskalyr_example_CyInsightCapture` depuis le répertoire de compilation (ajoutez `.exe` sous Windows)
pour créer une capture. Le [guide de traçage](.CyDocBuild/manual/fr/tracing.md) et le
[manuel local](Documentation/Documentation.html#/fr/tracing) décrivent le partage du runtime,
son déploiement et la lecture via CLI/MCP.

## Licence

**CySkalyr utilise la [licence MIT](LICENSE).** Copyright (c) 2026 MrMybal CyberAlien.

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [CySokl 0.3.1+](https://github.com/MrMybal/CySokl) | [MIT](Documentation/DocData/assets/notices/CySokl-MIT.txt) | Fondation C++ requise du même écosystème ; installée séparément. |
| [CyInsightLib 0.1.1](https://github.com/MrMybal/CyInsightLib) | [MIT](Documentation/DocData/assets/notices/CyInsightLib-MIT.txt) | Runtime partagé optionnel lorsque `CYSKALYR_TRACE=ON`. |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc) | [MIT](Documentation/DocData/assets/notices/CyDoc-MIT.txt) | Lecteur et génération du manuel ; indépendant du runtime C++. |
| [marked](https://github.com/markedjs/marked) | [MIT](Documentation/DocData/assets/notices/marked-LICENSE.md) | Compilation Markdown du manuel uniquement. |
| [PrismJS](https://github.com/PrismJS/prism) | [MIT](Documentation/DocData/assets/notices/prismjs-LICENSE) | Coloration du code à la génération uniquement. |
| [esbuild](https://github.com/evanw/esbuild) | [MIT](Documentation/DocData/assets/notices/esbuild-LICENSE.md) | Assemblage du lecteur à la génération uniquement. |

Le lecteur n’active aucun module multimédia optionnel. Conservez les notices complètes ; ce
tableau répertorie les composants sans remplacer les textes de licence.

## Références et liens

- [Manuel français à ouvrir localement](Documentation/Documentation.html#/fr/overview)
- [Historique des versions, en anglais](VERSION.md)
- [Exemples C++](examples/)
- [Dépôt](https://github.com/MrMybal/CySkalyr) · [Suivi des problèmes](https://github.com/MrMybal/CySkalyr/issues)
- [Architecture technique](docs/Architecture.md) · [Contrat d’intégration](docs/ConsumerHandoff.md)

<details>
<summary><strong>AI Usage</strong></summary>

- [Guide principal et index du manuel](Documentation/DocAI.md)
- [Compiler et intégrer la bibliothèque](.CyDocBuild/manual/fr/quickstart.md)
- [Carte de l’API publique](.CyDocBuild/manual/fr/api.md)
- [Sources et génération du manuel](.CyDocBuild/README.md)

</details>
