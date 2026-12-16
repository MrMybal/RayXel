# Historique de CyTexyr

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
