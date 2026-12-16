<table width="100%">
  <tr>
    <td width="300" align="left" valign="top">
      <a href="Documentation/Documentation.html#/fr/overview">Manuel</a><br>
      <a href="https://github.com/MrMybal/CySokl">Dépôt</a><br><br>
      <sub>README</sub><br>
      <a href="README.md">English</a> · <a href="README.fr.md">Français</a>
    </td>
    <td width="400" align="center" valign="middle">
      <strong>CySokl</strong><br><sub>Bibliothèque socle C++20</sub>
    </td>
    <td width="300" align="right" valign="top">
      <p><sub>Licence de la bibliothèque</sub><br><a href="LICENSE"><strong>MIT</strong></a></p>
      <p><sub>Version</sub><br><a href="VERSION.fr.md"><strong>0.3.1</strong></a><br><sub>Distribution des sources</sub></p>
    </td>
  </tr>
</table>

<h1 align="center">CySokl</h1>

**CySokl** est la bibliothèque socle C++20 de l'écosystème **Cyngine**. Elle fournit
types portables, détection CPU/SIMD, conteneurs, identifiants, allocateurs et diagnostics
aux jeux, plugins et outils. Elle a **zéro dépendance C++ tierce obligatoire**, se compile en
statique par défaut et propose une liaison partagée pour l'état commun du processus.

> **0.3.0** ajoute les chaînes dynamiques, la lecture de texte, les chemins et fichiers,
> les fils, mutex et horloges. Recompiler les consommateurs lors d'un changement
> de version mineure 0.x. Consulter les [notes de version et limites de compatibilité](VERSION.fr.md).

## Utiliser CySokl

Inclure `<cysokl/CySokl.h>` ou seulement les headers nécessaires au module. Lier la
cible exportée `CySokl::CySokl` depuis CySkalyr, Cyngine Core ou un projet autonome.

| Domaine | Composants |
| --- | --- |
| Plateforme | Macros OS, architecture et compilateur ; boutisme ; détection SIMD CPU et système à l'exécution |
| Types | Primitifs fixes, flags, `Version`, `Status`, `Result<T>`, handles, UUID, callbacks, `TypeId` |
| Hachage | XXH64 et FNV-1a, hachage par flux et constexpr, `Hasher`, `Name` interné de quatre octets |
| Conteneurs | `Vector`, `SmallVector`, `FixedVector`, `HashMap`, `HashSet`, `SlotMap`, tampons circulaires, bitsets, `Span` |
| Mémoire | Interface et politiques d'allocation, stockage aligné, hooks, comptage de références intrusif, gardes de portée |
| Texte | Chaînes fixes et dynamiques, conversion UTF, lecture de nombres et de booléens, aides ASCII |
| Système | Chemins, fichiers et dossiers, remplacement atomique de fichier, `Mutex`, `ConditionVariable`, `Thread`, horloges |
| Utilitaires | Arithmétique vérifiée, PRNG déterministes, `SpinLock`, handler d'assertion |

```cpp
#include <cysokl/CySokl.h>
#include <cstdio>

int main() {
    cysokl::SmallVector<cysokl::Name, 8> names;
    names.emplace_back("Spine_01");
    const auto id = cysokl::Uuid::generateV5(
        cysokl::Uuid::kNamespaceUrl, "/Game/Rock");
    std::printf("%zu %s %s\n", names.size(),
        cysokl::toString(cysokl::activeCpuBackend()), id.toString().c_str());
}
```

Utiliser une seule bibliothèque CySokl partagée lorsque noms, hooks d'allocation et
diagnostics traversent les DLL/plugins. Le [guide d'intégration](docs/ConsumerHandoff.md)
décrit ce contrat.

---

## Installation

Compiler les sources avec CMake 3.24+, un compilateur C++20 et un outil tel que Ninja.
Python 3 est facultatif pour les scripts d'aide. Windows nécessite les outils C++
Visual Studio ; Linux utilise GCC ou Clang. Des préréglages existent aussi pour
AppleClang et le NDK Android. La validation 0.3.1 consignée couvre Windows x64,
Linux x64 et Android arm64 (exécutée sur un Meta Quest 3) ; l'exécution macOS et
Windows ARM64 reste non validée.

```sh
git clone https://github.com/MrMybal/CySokl.git
cd CySokl
python scripts/build.py --install-prefix build/install
```

Le script configure Release, compile bibliothèque et exemples, lance les tests et
installe le paquet. Il trouve automatiquement l'environnement Visual Studio sous
Windows. La compilation C++ par défaut ne télécharge rien.

Depuis le projet consommateur :

```cmake
find_package(CySokl 0.3 CONFIG REQUIRED)
target_link_libraries(MyTarget PRIVATE CySokl::CySokl)
```

Faire pointer `CMAKE_PREFIX_PATH` vers le préfixe d'installation absolu. Ouvrir
[`Documentation/Documentation.html`](Documentation/Documentation.html#/fr/overview)
depuis les sources locales ou le paquet installé pour consulter le manuel anglais/français
avec recherche. Conserver son dossier `DocData/` adjacent ; la lecture ne nécessite
ni serveur ni Node.js.

## Sources, compilation et bibliothèques nécessaires

### Débogage et profilage

Activer l'[intégration CyInsightLib](Documentation/Documentation.html#/fr/tracing)
optionnelle pour réunir les portées de CySokl et de l'application dans une session
possédée par l'application :

```sh
python scripts/build.py --compiler cl --config RelWithDebInfo --build-dir build/trace --trace
build/trace/cysokl_example_CyInsightCapture.exe
```

L'exemple écrit `cysokl.cytrace`. `CYSOKL_TRACE=OFF` est le défaut et ne nécessite
aucun SDK. ON réutilise le runtime partagé du parent ou un paquet installé, sinon
récupère le tag GitHub public épinglé `v0.1.1`. Utiliser `--cyinsight-source` pour des
sources locales, ou `CYSOKL_TRACE_FETCH=OFF` avec un paquet installé. Sous Linux,
sélectionner `g++` et omettre `.exe`. Le [guide](Documentation/Documentation.html#/fr/tracing)
couvre le déploiement DLL, les logs, les tailles demandées en allocation, la
croissance des tampons et la durée de vie des threads/sessions.

<details>
<summary>Préréglages et options de compilation</summary>

Depuis un environnement de compilation configuré :

```sh
cmake --preset windows-msvc-release
cmake --build --preset windows-msvc-release
ctest --preset windows-msvc-release
```

Sous Linux, utiliser `linux-gcc-release`. Les autres préréglages sont dans
[CMakePresets.json](CMakePresets.json).

| Option | Défaut | Effet |
| --- | --- | --- |
| `CYSOKL_BUILD_TESTS` | OFF | Tests de régression et contrôles des headers publics |
| `CYSOKL_BUILD_EXAMPLES` | OFF | Trois exemples exécutables |
| `CYSOKL_BUILD_MEASUREMENTS` | OFF | Exécutable de mesure |
| `CYSOKL_SANITIZE_ADDRESS` | OFF | ASan, avec UBSan sur les chaînes Clang/GCC configurées |
| `CYSOKL_SANITIZE_THREAD` | OFF | TSan sur les chaînes Linux/macOS compatibles |
| `CYSOKL_WARNINGS_AS_ERRORS` | OFF | `/WX` ou `-Werror` |
| `CYSOKL_BUILD_SHARED` | OFF | État commun à l'exécutable et aux plugins |
| `CYSOKL_BUILD_TIER` | vide | `Shipping` désactive les rapports ensure |
| `CYSOKL_TRACE` | OFF | Portées, métriques et logs de diagnostic CyInsightLib optionnels |
| `CYSOKL_TRACE_FETCH` | ON | Autoriser la récupération du SDK uniquement si le traçage est actif |

Les préréglages activent tests, exemples et avertissements comme erreurs. Utiliser
`add_subdirectory` et la même cible exportée pour intégrer les sources. La
bibliothèque C++ par défaut nécessite seulement la bibliothèque standard, les intrinsèques du
compilateur et les threads de la plateforme résolus par CMake. La génération de la
documentation utilise une chaîne d'outils distincte et épinglée.

</details>

---

## Licence

**[MIT](LICENSE)** — Copyright © 2026 MrMybal CyberAlien.
La compilation CySokl par défaut n'embarque aucune bibliothèque C++ tierce. Son implémentation XXH64 suit
la spécification publique sans importer les sources xxHash.

La documentation dispose de ses propres outils de génération et notices du lecteur :

| Bibliothèque · sources | Licence · texte | Utilisation / périmètre |
| --- | --- | --- |
| [CyInsightLib 0.1.1](https://github.com/MrMybal/CyInsightLib) | [MIT](Documentation/DocData/licenses/CyInsightLib.txt) | Runtime partagé de profilage optionnel, activé uniquement par `CYSOKL_TRACE` |
| [CyDoc 0.2.0](https://github.com/MrMybal/CyDoc/tree/v0.2.0) | [MIT](Documentation/DocData/licenses/CyDoc.txt) | Lecteur HTML et génération du manuel ; distinct du runtime C++ |
| [marked](https://github.com/markedjs/marked) | [MIT](Documentation/DocData/licenses/marked.txt) | Compilation Markdown à la génération |
| [PrismJS](https://github.com/PrismJS/prism) | [MIT](Documentation/DocData/licenses/PrismJS.txt) | Coloration du code à la génération |
| [esbuild](https://github.com/evanw/esbuild) | [MIT](Documentation/DocData/licenses/esbuild.txt) | Assemblage du lecteur à la génération |

Le tableau indexe les notices complètes conservées dans `Documentation/DocData/licenses/`.

## Références et liens

- [Manuel français](Documentation/Documentation.html#/fr/overview) · [English manual](Documentation/Documentation.html#/en/overview)
- [Notes de version](VERSION.fr.md) · [Dépôt des sources](https://github.com/MrMybal/CySokl) · [Suivi des problèmes](https://github.com/MrMybal/CySokl/issues)
- [Architecture](docs/Architecture.md) · [Conventions et macros](docs/ConventionsAndMacros.md)
- [Conteneurs et mémoire](docs/ContainersAndMemory.md) · [Noms, UUID et hachage](docs/NameUuidAndHashing.md) · [Utilitaires fondamentaux](docs/FoundationUtilities.md)
- [Intégration des consommateurs](docs/ConsumerHandoff.md) · [Exemples](examples)

<details>
<summary><strong>AI Usage</strong></summary>

- [Guide principal du manuel](Documentation/DocAI.md) — pages disponibles, routes et contrat du lecteur.
- [Compiler et intégrer CySokl](docs/ConsumerHandoff.md) — consommateurs et frontières entre modules.

</details>
