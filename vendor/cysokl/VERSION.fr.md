# CySokl — Historique des versions

La version est définie dans `include/cysokl/types/Version.h`
(`CYSOKL_VERSION_MAJOR/MINOR/PATCH`) et lue par `CMakeLists.txt`.
Le paquet installé utilise la compatibilité `SameMajorVersion`.

[English](VERSION.md)

## Documentation et distribution

L'intégration CyInsightLib optionnelle utilise `CYSOKL_TRACE` (OFF par défaut).
Les compilations instrumentées partagent le runtime de l'application et signalent
les demandes d'allocation, croissances de conteneurs, internements de noms,
générations d'UUID, détection CPU initiale et diagnostics. L'exemple possède la
session et écrit une capture `.cytrace`. Le
[guide de traçage](Documentation/Documentation.html#/fr/tracing) décrit la préparation,
les consommateurs installés et les durées de vie. La bibliothèque par défaut reste sans dépendance.

L'API 0.2.0 est décrite dans le [manuel local](Documentation/Documentation.html#/fr/overview)
anglais/français complet, généré avec CyDoc 0.2.0. CMake installe le manuel complet,
les deux README et historiques. Ces ajouts documentaires ne changent ni l'API C++
ni la version de la bibliothèque.

Aucune désignation de maturité Alpha/Beta/Stable n'a été attribuée dans les notes
du projet. Signaler les bugs reproductibles dans le
[suivi des problèmes](https://github.com/MrMybal/CySokl/issues).
Les limites ci-dessous ne constituent pas une liste de tickets de bugs confirmés.

### Compatibilité et limites connues

- Les identifiants Name et hachages de pointeurs sont locaux au processus. Persister les noms en texte.
- Les copies statiques de DLL distinctes ne partagent pas l'état global ; utiliser une seule CySokl partagée.
- La conversion de casse Name est limitée à l'ASCII ; la mémoire internée ne fait que croître.
- La version 0.2 change les signatures des templates de conteneurs et le SOVERSION partagé en 0.2 ;
  la version 0.3 ajoute des symboles exportés et passe le SOVERSION partagé en 0.3.
- Windows x64 et Linux x64 ont une validation 0.3.1 consignée (MSVC, clang-cl, GCC, Clang 18 et
  la chaîne Clang 23.1.7 de Cyngine dans ses quatre paliers). La 0.3.1 Android arm64 tourne sur
  un Meta Quest 3 (NDK r27c, statique et partagée) : toutes les suites passent.
- Windows ARM64 a seulement des contrôles syntaxiques. L'exécution macOS n'est pas couverte par
  la validation consignée.
- Les conteneurs nécessitent une synchronisation externe, sauf le contrat explicite de la file SPSC.
- Un échec d'allocation ou un panic de contrat est fatal, même sans exceptions.

## 0.3.1 — 2026-12-04

Version de correctif : aucune modification de l'interface, même SOVERSION 0.3.

- Le traçage optionnel fige CyInsightLib 0.1.1 (tag `v0.1.1`, commit `bc84472` : fonctions de
  script, portées explicites et pistes de coroutines), désormais dans un dépôt public, et exige la
  0.1.1 d'un paquet installé. L'instrumentation de CySokl l'utilise telle quelle. La compilation
  par défaut reste sans dépendance.
- Les chemins d'agrandissement de `String` (`append`, `appendFormat`, `insert`, `resize`)
  écrivent dans le tampon renvoyé par `grow()`. Avec le traçage actif, GCC 13 en `-O3` signalait
  une écriture au-delà du stockage interne dans `resize` (faux positif : le texte était passé sur
  le tas) ; le code le rend désormais visible.
- `scripts/build_android.py --trace [--cyinsight-source <dossier>]` construit et exécute les tests
  instrumentés sur un appareil, dans son propre dossier de construction, sans toucher aux préfixes
  standard.

## 0.3.0 — 2026-12-04

Ajouts demandés par Cyngine, qui les avait écrits dans sa copie de CySokl 0.2.0 (`ec939d4`) ;
leur interface publique est inchangée, donc le code du moteur compile tel quel sur cette version.
La version mineure change parce que des symboles exportés s'ajoutent ; la bibliothèque partagée
passe en SOVERSION 0.3. `find_package(CySokl 0.2 ...)` trouve encore cette version
(`SameMajorVersion`), mais le code qui utilise les types ci-dessous doit demander 0.3.

- **Texte** — `String` / `BasicString<A>` (`text/String.h`) : chaîne dynamique, 15 octets dans
  l'objet, politique d'allocateur des conteneurs. `parseInteger`, `parseUnsigned`, `parseNumber`,
  `parseBool` et les aides ASCII `trim`, `equalsIgnoreCase`, `findIgnoreCase`... (`text/Parse.h`).
- **Fichiers** — `Path` (`io/Path.h`) et `cysokl::fs` (`io/FileSystem.h`) : requêtes, dossiers,
  lecture et écriture de fichiers entiers, `writeFileAtomic`, `File`.
- **Fils et temps** — `Mutex`, `ConditionVariable` (`thread/Mutex.h`), `Thread`, `thisThread`
  (`thread/Thread.h`), `monotonicNanoseconds`, `systemNanoseconds` (`time/Clock.h`).
- `CySokl.h` inclut les sept nouveaux en-têtes. Quatre nouvelles suites de tests (42 cas) :
  `StringRegression`, `ParseRegression`, `FileSystemRegression`, `ThreadRegression`.
- `CYSOKL_TRACE_ENABLED` suit `CYINSIGHTLIB_ENABLED` et `CYSOKL_BUILD_SHIPPING` suit
  `CYNGINE_BUILD_SHIPPING` quand ils ne sont pas définis ; sans ces macros, rien ne change.
  Cyngine peut maintenant copier CySokl sans le modifier.
- Clang 23 signale `__COUNTER__` (utilisé par `CY_ANON_VAR`) sous `-Wpedantic` : le CMake ajoute
  `-Wno-c2y-extensions` quand le compilateur connaît l'option.
- `Assert_InjectableHandler` passe en palier Shipping, où `CY_ENSURE` ne rapporte rien.
- `Uuid.cpp` compile dans une construction regroupée : toutes les sources peuvent former une
  seule unité de traduction.
- `String::assign` avec une vue sur la chaîne elle-même copie au plus ce qui suit le décalage.
  GCC 13 en `-O3` y signalait un débordement du tampon interne (le nouveau code n'avait été
  compilé qu'avec Clang).
- Tests : `cysokl_trace_disabled` passe par le lanceur TSan comme les autres tests, et le
  contrôle syntaxique Windows ARM64 saute `TraceIntegration.cpp`, qui demande le SDK CyInsightLib.
- `CYSOKL_CYNGINE_STRICT` / `CYSOKL_CYNGINE_TIER` reproduisent les options du moteur et ses quatre
  paliers ; `scripts/validate_cyngine.py` les lance avec la chaîne Clang 23.1.7 du moteur ;
  [docs/BuildManifest.md](docs/BuildManifest.md) dit ce qu'un autre système de construction doit
  savoir.

## 0.2.0 — 2026-11-29

Jalon 4 : ajouts fondamentaux. La version mineure change car les signatures de
templates changent (paramètre d'allocateur des conteneurs) et des symboles exportés
sont ajoutés ; la bibliothèque partagée utilise désormais SOVERSION 0.2.
`find_package(CySokl 0.1 ...)` accepte toujours cette version (`SameMajorVersion`),
mais le code qui nécessite les types suivants doit demander 0.2.

- **Allocateurs** — interface `Allocator` (`allocate`, `deallocate` avec taille,
  `reallocate`, `name`), `defaultAllocator()`, politiques `GlobalAllocator` sans
  surcoût et `AllocatorRef` d'un pointeur, `allocatorNew` / `allocatorDelete`.
  `SmallVector`, `RingBuffer`, `SpscRingBuffer`, `DynamicBitset` (désormais
  `BasicDynamicBitset<A>`) et `HandlePool` acceptent la politique en dernier paramètre.
  Déplacements et échanges transfèrent allocateur et tampon. `HandlePool`
  n'utilise plus `std::vector`.
- **Conteneurs** — `Vector<T>`, `HashMap<K, V>`, `HashSet<K>`, `SlotMap<Handle, T>`.
- **Identité** — `hashOf`, `hashOfAll`, `Hasher`, `EqualTo`, `GenHandle::hash()`,
  `TypeId`, `typeName`, `TypeInfo`, `CY_STABLE_TYPE_NAME`.
- **Propriété** — `RefCounted`, `LocalRefCounted`, `IntrusivePtr`, `makeRef`.
- **Texte** — `FixedString<N>`, conversions UTF-8 / UTF-16 / UTF-32 / `wchar_t` (`Utf.h`).
- **Calcul** — `narrowCast`, `checkedCast`, `tryCast`, `saturateCast`, `fitsIn`,
  `roundTrips`, `addOverflow` / `subOverflow` / `mulOverflow`, `saturatingAdd` /
  `Sub` / `Mul` ; `Pcg32`, `Xoshiro256`, `SplitMix64`.
- **Threads** — `SpinLock`, `LockGuard`.
- **Niveaux de compilation** — `CYSOKL_BUILD_DEBUG / DEVELOPMENT / SHIPPING`,
  `CYSOKL_BUILD_TIER_NAME`, option CMake `CYSOKL_BUILD_TIER` ; les rapports
  `CY_ENSURE` sont supprimés en Shipping (`CYSOKL_ENABLE_ENSURES`).
- **Tests** — `cysokl_foundation_regression` ; le test sans exceptions couvre les nouveaux types.

## 0.1.0 — 2026-11-29

Première implémentation complète du plan d'architecture (jalons 0 à 3).

- **Jalon 0** — paquet CMake 3.24 (`CySokl::CySokl`), préréglages MSVC, clang-cl,
  GCC, Clang, AppleClang et NDK Android, `Platform.h`, `Macros.h`, `Endian.h`,
  `Cpu.h` (CPUID + XCR0, HWCAP, sysctl, `IsProcessorFeaturePresent`, cœurs et caches),
  `Primitives.h`, `BitFlags.h`, `Version.h`, `AlignedAlloc.h` avec hooks,
  `ScopeGuard.h`, `Assert.h`.
- **Jalon 1** — `Status`, `Result<T>`, `CY_TRY`, `GenHandle`, `GenHandle64`,
  `HandlePool`, `Uuid` v4/v5, `FunctionRef`, `SmallFunction`, XXH64 en un appel,
  par flux et constexpr, FNV-1a, `Name` avec table partitionnée, recherches sans
  verrou et mode insensible à la casse.
- **Jalon 2** — `Span`, `SmallVector`, `FixedVector`, `RingBuffer`,
  `SpscRingBuffer`, `FixedBitset`, `DynamicBitset`.
- **Jalon 3** — `cysokl_measurements`, trois exemples, scripts `build.py`,
  `validate.py`, `build_android.py`, documentation, contrat pour CySkalyr et
  Cyngine Core et vérification de l'installation.
- **Compilation partagée** — `CYSOKL_BUILD_SHARED=ON` produit une DLL / .so / .dylib
  avec visibilité cachée, exports `CYSOKL_API`, `CYSOKL_SHARED` transmis aux
  consommateurs et SOVERSION 0.1. L'exécutable, Cyngine Core et les plugins
  partagent un état unique ; couvert par `cysokl_shared_state_across_modules`
  et le contrôle d'installation partagée.
