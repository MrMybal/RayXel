# Historique de CyTexyr

## Non publié

Corrections de l'audit des librairies du 2026-12-22 (numéros de sa fiche). Le format `.cytex` reste
en 1.0. « À recuire » signale les textures dont les octets cuits changent.

- **B2** - Un texel infini ou NaN ne noircit plus les mips autour de lui. Les mips, `resizeImage`,
  HDRI <-> cubemap, la conversion de gamut et la cuisson (images de couleur) comptent un NaN comme 0
  et les infinis, ou les valeurs au-delà de 1e18, comme ±65504. Le mip 0 de `generateMipmaps` reste
  tel quel. À recuire : les images HDR avec des texels infinis.

- **B3** - `preserveAlphaCoverage` n'amincit plus les feuillages. Parmi les échelles d'alpha qui
  donnent le nombre de texels voulu, elle gardait la plus petite, qui ramenait les texels opaques au
  seuil : avec un alpha net (0 ou 1), tous les mips sortaient à 0,5 et le filtrage bilinéaire perdait
  les bords (50 % -> 44 % -> 38 % sur des bandes de 16 pixels). L'alpha n'est plus touché quand il
  donne déjà le compte ; sinon le seuil passe à mi-chemin entre le dernier texel couvert et le
  premier non couvert. À recuire : les textures cuites avec `preserveAlphaCoverage`.

- **B6** - `resizeImage`, donc `maxDimension`, garde chaque canal dans la plage de la source, comme les
  mips. La réduction d'un HDRI ne laisse plus de texels noirs autour des lumières fortes. Les appels
  directs à `resizeImage` perdent aussi leurs dépassements. À recuire : les textures réduites par
  `maxDimension`.

- **B1** - `ThreadPoolJobSystem::parallelFor` ne peut plus attendre sans fin. Un fil réveillé après la
  fin de son lot pouvait entrer dans le suivant avec un ancien numéro : une tâche faite deux fois, et
  un compte de fin jamais atteint. Les hôtes qui ont leur propre `IJobSystem` n'étaient pas touchés.

- **B4** - Un DDS ancien en 32 bits sans masque alpha (`X8R8G8B8`, `X8B8G8R8`) se charge opaque : son
  octet inutilisé, souvent 0, était lu comme alpha. API : nouveau champ `ContainerInfo::opaqueAlpha`,
  pour les hôtes qui lisent eux-mêmes les plages d'octets. À recuire : les textures issues de ces
  fichiers.

- **B5** - Un DDS sans en-tête DX10 (DXT1, DXT5, RGBA8...) ne dit pas son espace de couleur. `loadImage`
  suppose maintenant sRGB quand l'usage est `albedo` ou `ui` (sauf formats flottants, BC4 et BC5) ; tout
  autre usage reste linéaire et `overrideColorSpace` garde la priorité. La cuisson encodait ces
  couleurs deux fois (gris 128 -> 188). API : nouveau champ `ContainerInfo::colorSpaceStated`, faux
  pour ces fichiers, dont `colorSpace` reste `linear`. À recuire : les textures d'albédo et
  d'interface issues de DDS anciens.

- **B7** - `MipStreamer` ne chasse le détail des textures moins importantes que si cela fait assez de
  place. Sinon le chargement était abandonné mais le détail perdu, relu puis rechassé à chaque mise à
  jour (6 chargements et 6 évictions par image dans une scène immobile).

- **B8** - La fin tardive d'une lecture ne compte plus pour une autre texture. `MipStreamer` : quand une
  texture est retirée pendant un de ses chargements, sa poignée n'est pas redonnée avant que ce
  chargement soit signalé (`onMipLoaded` ou `onMipLoadFailed`, à appeler même après `removeTexture`).
  Les poignées restent petites et denses, car des hôtes s'en servent d'indice de tableau ; il n'y a donc
  pas de génération dans leurs bits hauts. `SvtPageTable` avait le même défaut après un nouvel `init`,
  et écrivait hors de ses tableaux quand la texture précédente était plus grande : API, nouveau champ
  `SvtTileRequest::generation` (rendre la demande telle quelle).

- **O1** - Une cuisson SVT encode les mips en tuiles une seule fois, dans les tuiles, et recopie leurs
  blocs dans `CookedTexture::image`, qui contient toujours tous les mips, à l'octet près comme avant.
  Elle coûte maintenant presque autant qu'une cuisson classique (c'était 1,8 fois plus long pour une
  texture BC7 de 4096).

- **O3** - `MipStreamer` ne relit plus un mip sans cesse quand le niveau voulu oscille autour d'un
  entier (80 Mio en 100 images pour une texture de 4096 entre 0,98 et 1,02, maintenant 0). Nouveau
  réglage `MipStreamerConfig::releaseMargin`, 0,25 par défaut : un mip est libéré quand le niveau voulu
  est plus grossier d'autant ; si la mémoire manque, les mips gardés par la marge partent les premiers.
  Le comportement change pour les hôtes qui donnent des niveaux fractionnaires. Les niveaux entiers
  s'appliquent comme avant.

- **A1** - Les mips pondèrent la couleur par l'alpha : ce que cache un texel transparent ne teinte plus
  les texels visibles (feuilles vertes à 204 sur du noir transparent : 204 aux mips 2 et 4 au lieu de
  164 et 149). Nouveau réglage `MipSettings::alphaWeighting`, actif par défaut pour les usages `albedo`
  et `ui` ; à couper pour des couleurs prémultipliées ou quand l'alpha n'est pas une opacité
  (`cytexyr_cli cook --no-alpha-weight`). Les couches d'alpha constant ne changent pas d'un bit.
  Nouvelle variante de `resizeImage` qui prend un `MipSettings` et réduit toutes les couches comme on
  construit un mip ; `maxDimension` s'en sert, avec la borne, la couverture alpha et les bords de cube
  des mips. À recuire : les textures `albedo` et `ui` dont l'alpha
  varie, et les textures réduites par `maxDimension`.

- **B9** - Textures virtuelles : quand une tuile plus grossière remplace la tuile voulue, l'adresse se
  mesure depuis cette tuile. Avec un mip de taille impaire, et à `u` ou `v` = 1 pour toute taille, la
  lecture pouvait tomber au bord opposé de l'emplacement (fines lignes parasites pendant le
  chargement). `SvtPageTable::translate` et `svtTranslate` dans `CyTexyrShared.slang` ; les shaders qui
  ont une copie de ce code ont besoin de la même correction.

- **B10** - `maxDimension` donne exactement cette taille au plus grand côté. Une taille sur sept
  sortait trop courte d'un texel (564 réduit à 511 au lieu de 512). L'autre côté est arrondi au texel
  le plus proche, et non plus vers le bas : il peut en gagner un.

- **B11** - `maxDimension` réduit correctement les normales. La carte Toksvig est réduite avec son
  image, et le relief perdu élargit la rugosité du mip 0 ; cette cuisson échouait. Le mip 0 d'une carte
  de normales réduite est fait de normales unitaires (longueur moyenne de 0,87 avant sur un relief
  fin). À recuire : les cartes de normales réduites par `maxDimension`.

- **B12** - Espace de couleur, deux cas. Un KTX2 au format `_SRGB` ou à la courbe sRGB, mais dont les
  primaires ne sont pas précisées, est lu comme `srgb` au lieu de `data` ; un format `_SRGB` compte
  comme sRGB même si le descripteur dit linéaire. `equirectToCubemap`, `cubemapToEquirect` et
  `fixCubemapEdges` font la moyenne en lumière linéaire pour les images qui ont la courbe sRGB (damier
  noir et blanc : 0,735 au lieu de 0,50). Les environnements HDR linéaires ne changent pas.

- **B13** - `CytexReader` : `readMip`, `readSvtTile` et `tailSubresource` sur un lecteur non ouvert
  rendent une erreur au lieu de planter. `loadImage` compare l'image annoncée à la taille du fichier
  `.cytex` avant de l'allouer (176 octets pouvaient demander plus de 1 Gio). `readCytexAsset`,
  `readKtx2Info` et `readDdsInfo` refusent une dimension en désaccord avec les couches, la profondeur
  ou la forme des faces (un cube d'une couche passait), et `readCytexAsset` un mip en tuiles dans un
  fichier sans taille de tuile (c'était une division par zéro). Les fichiers écrits par CyTexyr ne
  sont pas concernés.

- **C1** - Windows : un fichier absent dont le nom sort de la page de code donne `notFound` au lieu
  d'une exception (`FileReadSource::open`, `loadImage`, `saveImage`), et `imageFileFormatFromPath` rend
  `automatic` pour une telle extension au lieu d'arrêter le programme. Les chemins des messages sont en
  UTF-8.

## 0.1.2 (2026-12-16)

Corrections signalées par Cyngine (deuxième envoi, 2026-12-13). Aucun changement d'API, de format
ni de résultat numérique.

- `SvtPageTable` : pour une texture dont la taille n'est pas un multiple de la tuile
  (2*k*tileSize + 1 pixels : 257, 513, 1025...), la tuile demandée et la parente d'une tuile non
  résidente sont bornées à la grille de chaque mip. La dernière tuile d'un mip pouvait désigner,
  dans le mip suivant, une case après la fin de sa ligne : le nœud d'une autre tuile, ou au-delà de
  la table de pages sur la dernière ligne. Test : `testSvtPageTableOddSizes` (513×257, tuiles de
  128) dans `cytexyr_streaming_svt_regression`.
- SIMD : `src/simd/KernelsGeneric.h` est propre à chaque noyau (espace de noms anonyme). Ses
  modèles, instanciés avec le même `ScalarV4` dans les objets scalaire, SSE2, AVX2 et AVX-512,
  avaient une liaison externe et l'éditeur de liens n'en gardait qu'une copie : peut-être celle
  d'AVX-512, une instruction illégale sur un processeur sans AVX-512. Nouveau test
  `cytexyr_simd_linkage` : il lit les objets SIMD avec `nm` (`CMAKE_NM`) et échoue sur tout modèle
  resté externe.
- Trace : quand `CYTEXYR_TRACE` n'est pas défini (un hôte qui compile les sources avec sa propre
  construction), elle suit `CYINSIGHTLIB_ENABLED`. Le CMake le définit toujours d'après l'option
  `CYTEXYR_TRACE`. Nouveau test `cytexyr_trace_follows_insight`.
- Validé avec la chaîne de Cyngine : Clang 23.1.7 (`clang-cl` sous Windows, `clang++` sous Linux),
  avertissements en erreurs, Debug, optimisé avec et sans `NDEBUG`, et `-O3` ThinLTO.

## 0.1.1 (2026-12-04)

- Profilage CyInsightLib optionnel avec `CYTEXYR_TRACE=ON`, runtime partagé et
  sessions possédées par l'application. Les portées et mesures couvrent traitement,
  encodage, E/S, workers et streaming de CyTexyr ; le code vendorié n'est pas instrumenté.
- Captures CLI avec `--trace <chemin>`, en rejoignant les workers avant l'arrêt de session.
- Dépendances du paquet CMake instrumenté et documentation bilingue du profilage.
  Le build par défaut reste sans dépendance au runtime de profilage.
- Le suivi épingle CyInsightLib 0.1.1 (`v0.1.1`, format de trace 1.1, version exacte car
  l'ABI du runtime n'est pas garantie d'une version à l'autre).

## 0.1.0 (2026-11-29)

Première version, avec le format `.cytex` 1.0.

- Paquet CMake : `CyTexyr::Runtime`, `ImageIo`, `Cook` et `CyTexyr`, presets et
  dépendances vendoriées avec manifeste SHA-256. Dispatch CPU, XXH64, système de
  tâches, formats de pixels, nombres half et structures SVT partagées C++20/Slang.
- Images et codecs PNG/JPG/TGA/BMP/HDR/EXR/DDS/KTX2, lecteurs KTX2/DDS sans dépendance
  tierce, pipeline couleur SIMD, assemblage ORM et conversion HDRI/cubemap.
- Mips Box/Triangle/Kaiser/Lanczos3 en lumière linéaire, normales renormalisées,
  rugosité Toksvig, préservation de couverture alpha, bords de cubemap, volumes et tableaux.
- Encodeurs BC1/BC3/BC4/BC5/BC6H/BC7 et ASTC optionnel, préparation de textures,
  lecteur/écrivain `.cytex`, interfaces de codecs de payloads et `cytexyr_cli`.
- Tuiles SVT de 128/256 texels avec bordures de 4/8, `MipStreamer` et `SvtPageTable`.
- Exemples, mesures, scripts, documentation et contrat d'intégration des consommateurs.

### Documentation du dépôt

Les README et notes de version sont disponibles en anglais et français. Le
manuel bilingue utilise CyDoc 0.2.0 ; ouvrez
[Documentation/Documentation.html](Documentation/Documentation.html#/fr/overview)
avec son dossier complet. Il couvre compilation, préparation, formats, streaming,
SVT, API publique et dépannage. CMake installe ce manuel lorsqu'il est présent.

### Limites

- La création des ressources GPU, les transferts et le rendu du feedback appartiennent au moteur.
- BC4/BC5 snorm et BC2 ne sont pas encodables ; DDS ne stocke pas ASTC ; la
  supercompression KTX2 (Basis/Zstd) n'est pas lue.
- L'écriture PNG est limitée à 8 bits ; le PNG 16 bits est lisible seulement.
- `CyTexyrShared.slang` n'a pas été compilé localement, faute de `slangc`.
- Windows x64 a été validé et Android ARM64 compilé ; Linux/macOS et l'exécution
  ARM64 n'ont pas été vérifiés ici.

Consultez le [suivi des problèmes](https://github.com/MrMybal/CyTexyr/issues) pour
les signalements. Cette liste décrit les limites connues et ne constitue pas un
inventaire complet des bugs.
