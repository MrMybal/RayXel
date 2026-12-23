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

Consultez les instructions d’intégration de CySokl 0.5.0 dans le [manuel local](Documentation/Documentation.html#/fr/overview)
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
  la version 0.3 ajoute des symboles exportés et passe le SOVERSION partagé en 0.3 ; la version
  0.4 ajoute des symboles exportés et un membre d'`AllocatorHooks`, et le passe en 0.4 ; la version
  0.5 range autrement les entrées des `HashMap` et `HashSet`, et le passe en 0.5.
- Windows x64 et Linux x64 ont une validation 0.5.0 consignée (MSVC, clang-cl, GCC, Clang 18 et
  la chaîne Clang 23.1.7 de Cyngine dans ses quatre paliers). La 0.5.0 Android arm64 tourne sur
  un Meta Quest 3 (NDK r27c, statique et partagée) : toutes les suites passent.
- Windows ARM64 a seulement des contrôles syntaxiques. L'exécution macOS n'est pas couverte par
  la validation consignée.
- Les conteneurs nécessitent une synchronisation externe, sauf le contrat explicite de la file SPSC.
- Un échec d'allocation ou un panic de contrat est fatal, même sans exceptions.

## 0.5.0 — 2026-12-22

Corrections de l'audit du 2026-12-22 (B1 à B10, O1, A1). Aucune signature publique ne change : le
code existant compile sans changement. La version mineure change parce que les `HashMap` et
`HashSet` rangent autrement leurs entrées, donc des modules compilés avec la 0.4.0 ne peuvent pas
en partager une avec cette version : la bibliothèque partagée passe en SOVERSION 0.5.
`find_package(CySokl 0.4 ...)` trouve toujours cette version (`SameMajorVersion`).

Corrections :

- `SlotMap`, `HandlePool`, `DynamicBitset` : un objet déplacé gardait ses compteurs (liste libre,
  emplacements retirés, handles vivants, nombre de bits) alors que son stockage était parti ; le
  réutiliser lisait hors limites. Il est maintenant vide et réutilisable comme un objet neuf.
- `Vector`, `SmallVector` : une taille dont le nombre d'octets ne tient pas sur 64 bits (`reserve`,
  `resize`, `assign`, `insert`) donnait un petit bloc avec une capacité énorme, et les écritures
  suivantes corrompaient le tas. Elle finit maintenant dans l'arrêt « out of memory » documenté.
  De même pour `FixedVector::insert(pos, count, value)`, dont le contrôle de capacité pouvait
  boucler, et pour un `DynamicBitset` de près de 2^64 bits, qui n'avait aucun stockage.
- `RingBuffer::reserve` et `SpscRingBuffer` : une capacité au-delà de 2^63, qu'aucune puissance de
  deux ne peut contenir, donnait en silence un anneau d'une case. Elle finit maintenant elle aussi
  dans l'arrêt « out of memory ».
- `Vector`, `SmallVector` : `insert` de plusieurs éléments et `resize` réallouaient à la taille
  exacte ; grandir par petits pas recopiait tout à chaque fois (coût quadratique), y compris dans
  `DynamicBitset::pushBack`. Ils doublent maintenant le bloc comme `push_back`. Le premier bloc
  d'un vecteur et `reserve` gardent la taille exacte ; `capacity()` après un `resize` ou un
  `insert` suivant peut valoir jusqu'au double d'avant.
- `HashMap`, `HashSet` : insérer les entrées d'une table dans une autre sans `reserve` avait un coût
  quadratique à certaines charges (les clés arrivent dans l'ordre des emplacements et s'entassaient
  d'un côté). La capacité participe maintenant au choix de l'emplacement. Fusionner deux grandes
  tables de même capacité demande toujours un `reserve` du total avant.
- `FixedString::appendFormat` avec un argument qui pointe dans la chaîne elle-même (`"%s"` de son
  propre `c_str()`) lisait ce qui était en train de s'écrire : `"ab"` suivi de `"x%s"` donnait
  `abxabx`. Le résultat est maintenant `abxab`, comme avec `String` depuis la 0.4.0. La sortie
  passe par un tampon de la capacité de la chaîne, sur la pile.
- `Path::replaceExtension` avec une partie du chemin lui-même (`p.replaceExtension(p.extension())`,
  `p.stem()`...) coupait le chemin avant de lire l'argument : `dir/file.txt` devenait `dir/file..`
  suivi d'un octet nul et du reste de l'ancienne extension. L'argument est maintenant copié d'abord.
- `rangeFloat(minimum, maximum)` des générateurs aléatoires pouvait rendre `maximum`, annoncé comme
  exclu, quand les derniers tirages s'arrondissaient à cette valeur (environ un tirage sur
  14 millions pour `[1, 2)`). Il rend maintenant le `f32` juste au-dessous. Tous les autres tirages
  gardent leur valeur.
- `fs::remove` et `fs::removeAll` sous Windows échouaient sur un fichier ou un dossier en lecture
  seule (un objet Git, par exemple) après 0,13 s de nouvelles tentatives inutiles. Ils le
  suppriment maintenant tout de suite, comme sous POSIX, sans changer l'attribut de ses autres
  liens physiques.
- `fs::copyFile` sous POSIX créait chaque copie avec les droits 0644 : un script n'était plus
  exécutable, un fichier privé (0600) devenait lisible par tous. La copie a maintenant les droits
  de la source, comme sous Windows. Une copie qui échoue en route (disque plein, erreur de
  lecture) ne laisse plus de fichier tronqué.
- `fs::writeFileAtomic` sous POSIX remplaçait un fichier par un autre aux droits 0644, quels que
  soient ceux de l'ancien. Le nouveau fichier garde maintenant les droits de celui qu'il remplace.
- `Thread::Desc::stackSize` sous Windows était la mémoire engagée tout de suite, pas la taille de la
  pile : demander 256 Kio réservait toujours le 1 Mio de l'exécutable, demander 8 Mio consommait
  8 Mio immédiatement. C'est maintenant la réserve, comme sous POSIX. Une taille de plus de 32 bits
  (elle était coupée en silence), ou que POSIX refuse (la pile par défaut servait en silence), fait
  rendre `InvalidArgument` à `start`.

Vitesse :

- `Vector`, `SmallVector`, `FixedVector` : les suites d'éléments trivialement copiables sont copiées
  et remplies d'un bloc au lieu d'un élément à la fois. Sur 100 Mio de `u8`, `assign` prend 8 ms au
  lieu de 90 ms et un remplissage 5 ms au lieu de 56 ms, comme `std::vector`.

Changements de résultat et compatibilité binaire :

- Hors de Windows, les fichiers faits par `copyFile` et `writeFileAtomic` ont les droits de la source
  ou du fichier qu'ils remplacent, et non plus toujours 0644.
- **L'ordre de parcours des `HashMap` et `HashSet` change une fois.** Il était et reste non
  spécifié, et il est le même à chaque exécution pour les mêmes opérations. Ce qui est écrit dans
  cet ordre (fichiers, hachages d'un contenu, résultats de référence) diffère de la 0.4.0.
- Une `HashMap` ou une `HashSet` remplie par du code compilé avec les en-têtes 0.4.0 ne peut pas
  être lue par du code compilé avec ceux-ci : recompiler ensemble tous les modules qui en partagent
  une.

## 0.4.0 — 2026-12-16

Corrections et ajouts faits par Cyngine dans sa copie de CySokl 0.3.1 (`a2a6c2d`), deuxième envoi
du 2026-12-13, plus `fs::sameFile` (jalon 16 du moteur). Le code existant compile sans
changement. La version mineure change parce que des symboles exportés s'ajoutent et
qu'`AllocatorHooks` reçoit un membre : la bibliothèque partagée passe en SOVERSION 0.4.
`find_package(CySokl 0.3 ...)` trouve toujours cette version (`SameMajorVersion`).

Corrections :

- `String` : affecter un texte vide (`= ""`, `assign({})`, copie d'une `String` vide) remettait la
  longueur à zéro sans écrire le zéro final : `c_str()` montrait encore l'ancien texte.
- `String::appendFormat` avec un argument qui pointe dans la chaîne elle-même (`"%s"` de son
  propre `c_str()`) : la sortie écrasait le texte pendant sa lecture, et quand le résultat
  demandait un bloc plus grand l'argument était lu après la libération de l'ancien. Le texte est
  maintenant écrit à côté de son zéro final, ou dans le nouveau bloc tant que l'ancien vit.
- `thisThread::sleepFor` sous Windows : une minuterie haute résolution par fil
  (`CREATE_WAITABLE_TIMER_HIGH_RESOLUTION`) au lieu de `Sleep()`. Une milliseconde demandée dure
  environ 1,7 ms au lieu de 15,5 ms (un pas d'horloge du système) ; `Sleep()` reste le repli.
- `fs::copyFile` sous POSIX : copier un fichier sur lui-même (même nom, ou deux noms d'un même
  fichier) le vidait, la destination étant ouverte en écriture avant la lecture de la source. La
  copie est maintenant refusée (`InvalidArgument`) et le fichier garde son contenu, comme sous
  Windows.
- `parseNumber` prend `std::from_chars` partout où la bibliothèque standard l'a pour les
  flottants : `CYSOKL_HAS_FLOAT_CHARCONV` (`text/Parse.h`) vaut aussi 1 avec la libc++ 20 ou plus
  hors Apple, qui ne définit pas `__cpp_lib_to_chars`. Le NDK Android r30 prenait le repli
  `strtod`, qui refuse les nombres sous-normaux.

Ajouts :

- `thread/AddressWait.h` : `waitOnAddress`, `wakeOneOnAddress`, `wakeAllOnAddress` sur un
  `std::atomic<u32>` (`WaitOnAddress` sous Windows, `futex` sous Linux et Android,
  `__ulock_wait` sous macOS, pas encore compilé là). Windows lie `synchronization`.
- `processAlloc(taille, alignement)` et le membre facultatif `AllocatorHooks::allocateForProcess` :
  la mémoire gardée jusqu'à la fin du processus. La table des `Name` y prend ses blocs : un hôte
  qui compte sa mémoire à l'arrêt ne la voit plus comme une fuite.
- `fs::sameFile(a, b)` : vrai quand deux chemins mènent au même fichier ou dossier, quelle que soit
  leur écriture (volume et numéro du fichier, pas le texte).

Tests : 8 nouveaux cas (147 dans les neuf suites, 139 avant) et de nouveaux contrôles dans deux cas existants.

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
