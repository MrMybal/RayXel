# Scènes Intel pour le sandbox

Lancez [RayXel-Sponza.cmd](../RayXel-Sponza.cmd) après compilation et préparation des fichiers. Les scènes préparées apparaissent dans le menu **Scène** au démarrage de la visionneuse. Elles sont également accessibles en ligne de commande.

| Option | Contenu | Éclairage |
| --- | --- | --- |
| `--scene sponza` | Atrium Intel Sponza 2022 avec le complément Colorful Curtains | Soleil seul |
| `--scene sponza-base` | Même caméra et géométrie architecturale, sans les draps | Même soleil |
| `--scene jungle` | Zone de Jungle Ruins autour de la pyramide | Soleil et ciel uniforme |

Dans les deux versions de Sponza, le ciel est noir, les matériaux ne sont pas émissifs et les lampes ne produisent aucune lumière. La lumière indirecte vient des rebonds du soleil. Sa direction et sa puissance sont fixées pour ce test. Les textures glTF de couleur, de normales et de rugosité/métal sont importées. Le verre est approximé et les décalcomanies de salissure à 35 % d’opacité sont omises, car le lecteur utilise une découpe binaire.

**Page bas** alterne les scènes dans l’ordre du menu. Les **flèches** déplacent la caméra au sol, **Maj** accélère, le bouton gauche fait pivoter la vue et la molette règle le zoom. **Début** rétablit le cadrage. **Tab** compare le brut au résultat traité, **F9** bascule le plafond de 30 images par seconde et **F11** affiche les compteurs.

## Préparation locale

Les archives et les scènes converties restent hors de Git. Téléchargez les archives depuis la [bibliothèque Intel GPU Research](https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html). Placez uniquement les ZIP nécessaires dans `build/intel-scenes/` en utilisant les noms ci-dessous. Conservez les fichiers de crédits et de licence fournis avec chaque archive.

| Téléchargement | Nom local |
| --- | --- |
| [Sponza Base Scene](https://cdrdv2.intel.com/v1/dl/getContent/830833) | `Sponza.zip` |
| [Colorful Curtains](https://cdrdv2.intel.com/v1/dl/getContent/726650) | `Curtains.zip` |
| [Jungle Ruins](https://cdrdv2.intel.com/v1/dl/getContent/844047) | `JungleRuins.zip` |

À la racine du projet, utilisez Python 3.11 x64 avec NumPy et Pillow. Le traitement de Sponza lit les deux ZIP directement et produit les deux variantes dans `scenes/intel/`.

```powershell
python -m pip install numpy pillow
python scripts/intel_scenes.py sponza
.\RayXel-Sponza.cmd
```

Jungle Ruins nécessite aussi OpenUSD. Seules les couches de géométrie USD nécessaires au chargement sont utilisées. La conversion conserve des instances partagées et limite les placements par espèce avec une graine fixe. La scène est statique et simplifiée. Les transitions de feuillage, l’eau et le ciel peuvent différer de la scène complète.

```powershell
python -m pip install --target build/intel-scenes/python usd-core
python scripts/intel_scenes.py jungle --texture-size 512
.\build\win64-clang-release\rayxel_sandbox.exe --live --scene jungle --preset realtime-pt --width 1280 --height 720
```

## Comparer les modes

Pour mesurer une trajectoire répétable sans le coût de la fenêtre, utilisez le même cadrage et la même résolution. Le mode benchmark effectue douze images de chauffe avant de calculer les statistiques.

```powershell
.\build\win64-clang-release\rayxel_sandbox.exe --benchmark --scene sponza --preset realtime --width 1280 --height 720 --frames 96
.\build\win64-clang-release\rayxel_sandbox.exe --benchmark --scene sponza --preset realtime-pt --width 1280 --height 720 --frames 96
```

## Crédits

Sponza 2022 et Colorful Curtains proviennent de l’Intel Sample Library de Frank Meinl et Anton Kaplanyan. Le complément crédite Katica Putica, Cristiano Siqueira, Timothy Heath, Justin Prazen, Sebastian Herholz, Bruce Cherniak et Anton Kaplanyan. Jungle Ruins provient de l’Intel Sample Library de Cristiano Siqueira, Charlene Teets, Sebastian Herholz, Anton Sochenov et Anton Kaplanyan (2024). Les conditions et mentions complètes des archives sont recopiées dans `scenes/intel/*-credits.txt` par l’importateur.

## Comparer deux versions en mouvement

Les deux versions doivent contenir `rayxel_sandbox.exe`, leurs DLL, leurs modèles et leur propre dossier `shaders`. Le script utilise par défaut la copie d’origine conservée dans `build/bvh/before` et la version de `build/win64-clang-release`. Fermez les autres applications qui sollicitent le GPU si vous cherchez à isoler les performances du moteur.

```powershell
python scripts/benchmark_bvh.py --out results/bvh/essai --runs 3 --frames 228
python scripts/report_bvh.py results/bvh/essai
```

Le script alterne les deux exécutables. Il utilise Sponza avec les rideaux et la zone de la pyramide de Jungle Ruins. Il compare le mod ReSTIR PT Fidèle et les presets ReSTIR PT et DI/GI. Chaque passage démarre avec 12 images de chauffe, puis mesure la même orbite en 1280 × 720 avec CyNKP 2×, sans interpolation ni présentation. Les FPS correspondent à 1 000 divisé par le temps moyen en millisecondes. Le rapport retient la médiane des temps moyens des passages. Le CSV conserve aussi le 95e centile de chaque passage et, si disponible, la charge de la première carte NVIDIA avant chaque lancement.

## Niveaux de détail optionnels

Le mode normal conserve toute la géométrie des fichiers RXS. Pour tester le chargement à la demande dans le sandbox, utilisez `--stream-lod`. Le moteur choisit le niveau de détail d’un maillage partagé selon son instance la plus proche. Les surfaces à découpe alpha restent à pleine résolution. Le passage au niveau détaillé se fait à six rayons de la sphère englobante, le retour au niveau simplifié à huit rayons. Le lecteur remplace au plus un maillage par image après le chargement initial. Une lecture sur disque ou un changement de BLAS peut encore provoquer un pic de temps de rendu.

Le préparateur hors ligne se compile séparément avec les sources de meshoptimizer 1.3, CMake et Visual Studio. Remplacez le chemin de meshoptimizer par votre dossier contenant `src`. Régénérez les caches `.rxs.rxl` si vous modifiez les fichiers RXS. Ces caches sont locaux et restent hors de Git.

```powershell
cmake -S tools/rxs_lod -B build/bvh/lod -G "Visual Studio 17 2022" -A x64 -DMESHOPTIMIZER_DIR=C:/deps/meshoptimizer
cmake --build build/bvh/lod --config Release
.\build\bvh\lod\Release\rayxel_lod.exe scenes/intel/sponza.rxs scenes/intel/sponza-base.rxs scenes/intel/jungle.rxs
.\RayXel-Sponza.cmd --stream-lod
```
