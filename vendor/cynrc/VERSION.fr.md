# CyNRC 0.2.0

Distribution des sources. Cette version identifie la bibliothèque C++ dans `CMakeLists.txt` ; le lecteur documentaire est un composant distinct, **CyDoc 0.2.0**. Aucun SDK précompilé ni aucune release d’application autonome n’accompagne cet instantané.

## Contenu

- Sessions de cache CPU, dispositions de données et fonctions mathématiques C++/Slang correspondantes.
- Résolution des requêtes wavefront Vulkan, consultations inline FP16/vecteurs coopératifs et GI raster avec reconstruction bilatérale.
- Entraînement en ligne par suffixes, amorçage, factorisation de la réflectance, Adam et EMA via CyNNL.
- Configurations Ultra, Balanced et Lite, exemple Cornell Box et benchmarks GPU.
- README anglais/français complets et manuel bilingue hors ligne.

## Nouveautés de la 0.2.0 (CyNNL 0.4)

- **CyNNL 0.4.0** est obligatoire (les paramètres processeur sont des `cynnl::Vector<T>` ; voir `docs/migration-0.4.md` de CyNNL).
- **SPIR-V lu depuis un dossier ou fourni par l’hôte** : `CYNRC_EMBED_SPIRV=OFF`, `cynrc::vk::SpirvLibrary`, `VkNrcCreateInfo::shaderSource` ou `ExternalVkContext::shaderSource`. Chaque programme s’appelle `cynrc_…` ; la liste est dans `src/vk/programs.inc` et dans [docs/BuildManifest.fr.md](docs/BuildManifest.fr.md).
- **Formes enregistrées** pour chaque transfert : `recordUploadFromCpu`, `recordDownloadToCpu` + `applyDownloadToCpu`, `recordResetCache`, `recordTrainStateReadback`. Rien, dans le chemin de chaque image, ne soumet ni n’attend.
- **Un seul appel inline** pour les deux chemins : `cynrcEvalInline(…, space, desc, network)` dans `cynrc` et `cynrc_coopvec`, sur tampons liés (`CynnlInlineBuffers`) ou adresses de périphérique (`CynnlInlineAddresses`).
- **Adresses de périphérique** : `VkNrcCreateInfo::deviceAddressBuffers` et le bloc `NrcDeviceData` (`deviceDataAddress()`), avec `cynrcLoadDeviceData` et les fonctions d’ajout `…At`, pour les shaders hôtes dont les liaisons sont comptées.
- **Déterminisme** : `setWeightsFrozen` et `recordResetCache(cmd, staging, seed)` ; `deterministicTraining` pour des réductions ordonnées.
- **Mémoire et moteurs d’exécution** : la mémoire processeur de la session passe par `cynnl::setHostAllocator` ; `allocatedDeviceMemoryBytes()`, `activeInferBackend()`, `activeTrainBackend()`.
- **Unités** documentées : un même repère et une même unité pour les positions et la boîte de la scène (Cyveyl : centimètres relatifs à la caméra, la boîte donnée dans ce repère à chaque image).
- Le noyau inline a 11 liaisons (une source, `cynrc_inline_eval` et `cynrc_inline_eval_coopvec`) ; le rendu Cornell Box a ses propres cibles (`cynrc_cornell`, `cynrc_cornell_vk`).
- doctest est dans `third_party/` : la configuration ne télécharge rien.

## Non publié

Corrections de l’audit du 22 décembre 2026.

- **B1, les gros envois respectent le nombre de groupes de l’appareil.** Avec une requête par pixel en 4K, `recordResolveQueries` demandait 129 600 groupes dans une seule direction, alors que Vulkan n’en garantit que 65 535. Les envois indirects des requêtes et des données d’entraînement sont maintenant repliés sur deux directions, comme dans CyNNL. `recordInlineEval` avait le défaut inverse : son envoi était replié, mais son shader ignorait la seconde direction ; sur un tel appareil, les échantillons au-delà de 4,2 millions n’étaient jamais évalués. Résultats inchangés sur les appareils sans cette limite. `cynrc_indirect_dispatch` prend 20 octets de constantes au lieu de 16 : un hôte qui compile ou livre lui-même le SPIR-V de CyNRC doit le recompiler.
- **B4, les paramètres d’espace invalides sont refusés.** `setSpaceParams` acceptait sans erreur une boîte de scène NaN, vide ou inversée, et le cache devenait faux sans message. La fonction applique maintenant les règles de `create()` et renvoie un `Status` ; en cas d’erreur, la session garde ses paramètres. Les règles refusent aussi une boîte dont la taille dépasse un `float` et un mode de projection inconnu. `VkNrcSession::create` refuse une taille raster de plus de 2^32 - 1 pixels, qui donnait auparavant un petit tampon par débordement, et une version de CyNNL antérieure à la 0.4.0 ne compile plus. **API :** `CpuNrcSession::setSpaceParams` et `VkNrcSession::setSpaceParams` renvoient `Status` au lieu de `void` et ne sont plus `noexcept` ; les appels qui ignorent le résultat compilent toujours. Ajout : `validateSpaceParams()`.
- **O1, une session ne paie que les modes qu’elle utilise.** Les tampons de la GI raster (166 Mo avec 1920 × 1080 par défaut) et des requêtes (45 Mo avec 262 144 par défaut) étaient alloués même quand l’hôte évalue le cache dans ses propres shaders. `VkNrcCreateInfo::modes` prend maintenant les drapeaux `kNrcModeQueries`, `kNrcModeInlineEval` et `kNrcModeRasterGi`. Un mode écarté n’alloue aucun tampon et ne construit aucun pipeline, dont le noyau inline CoopVec qui prend des minutes avec certains pilotes ; ses capacités ne sont pas vérifiées et sa fonction `record*` renvoie une erreur. Un hôte qui se contente d’entraîner et de lire le cache dans ses shaders passe 0. La valeur par défaut, `kNrcModeAll`, ne change rien. Ajout : `VkNrcSession::modes()`.
- **A1, on peut dire au cache que la lumière a changé.** Après l’extinction d’une lampe, l’entraînement seul laissait 89 % de sa lumière dans le cache 4 images plus tard et 42 % après 16 images, car les poids moyennés que lisent les requêtes suivent les poids entraînés avec environ 100 pas de retard. `notifySceneChange(intensity, frames)`, sur les sessions CPU et Vulkan, fait que les prochains appels d’entraînement (8 par défaut) exécutent plus de pas d’optimisation et ne moyennent les poids que sur les tout derniers pas : il reste 14 % après 4 images et 5 % après 16. L’erreur du reste de la scène double pendant quelques images (0,12 au lieu de 0,06), puis est plus basse que sans l’appel après 16 (0,070 contre 0,079). Ces appels d’entraînement exécutent 8 pas d’optimisation au lieu de 2 (Ultra, Balanced) ou de 1 (Lite), et coûtent plus cher d’autant. Rien ne change pour un hôte qui n’appelle pas la fonction. Aucune boîte n’est demandée : tirer d’abord les échantillons d’entraînement de la zone modifiée a été mesuré, et cela y gagnait peu tout en dégradant le reste ; un hôte qui peut orienter ses suffixes d’entraînement a intérêt à en envoyer davantage là où la lumière a changé. **API :** ajout de `notifySceneChange()`, `sceneReaction()` et `cynrc/core/scene_change.hpp`. **Nouveau programme** `cynrc_blend_ema` : un hôte qui livre lui-même le SPIR-V de CyNRC doit l’ajouter.
- **B2, la GI raster à résolution réduite ne rend plus noirs les objets fins.** Là où les poids de profondeur et de normale rejetaient tous les échantillons basse résolution, `recordRasterGi` prenait le plus proche, même si c’était du ciel : l’éclairage indirect d’un objet fin devant le ciel valait 0. Il prend maintenant l’échantillon valide du voisinage 3 × 3 qui ressemble le plus au pixel (distance, profondeur et normale, avec les poids du filtre), et 0 seulement s’il n’y en a aucun. Les écarts de profondeur étaient aussi divisés par 0,1 unité au moins, si bien que les surfaces à moins de 0,1 unité étaient mélangées par-dessus leurs bords ; ils sont maintenant purement relatifs, et l’image ne dépend plus de l’unité de longueur. **Les résultats** ne changent que pour ces pixels : en demi et quart de résolution, là où tous les poids étaient nuls, ou là où la profondeur est inférieure à 0,1 unité. `cynrc_raster_gi_upsample` doit être recompilé par un hôte qui livre lui-même le SPIR-V de CyNRC ; son interface est la même.
- **B3, deux entraînements dans un même tampon de commandes sont ordonnés.** `recordTrain` et `recordResolveTrainingOnly` remettaient à zéro leurs compteurs internes sans attendre les passes précédentes qui s’en servent : un second appel dans le même tampon de commandes pouvait les effacer pendant leur lecture. Une barrière les précède maintenant. Aucun changement d’API ni de résultat.

## Limites actuelles

- CyNNL 0.4.0 ou plus récent est obligatoire, en dépôt source voisin (par défaut) ou en paquet installé (`CYNRC_USE_INSTALLED_CYNNL=ON`). CyNRC ne fournit pas encore lui-même de paquet install/export.
- Les chemins Vulkan dépendent du pilote, des fonctions activées par l’hôte et du backend CyNNL choisi. Les vecteurs coopératifs sont optionnels ; le programme inline CoopVec est gros et lent à construire par le pilote sans cache de pipelines.
- Les shaders inline lisent les tampons d’entraînement vivants de CyNNL (contrat inline CyNNL) : ni copie ni synchronisation au-delà d’une barrière après l’entraînement.
- L’hôte gère le rendu, la durée de vie des ressources, la soumission des files et la synchronisation avec ses passes et images en vol.
- Les mesures de performance et de qualité décrivent la charge fournie, sans couvrir toutes les scènes ni tous les GPU.
- Téléchargez le dépôt complet puis ouvrez `Documentation/Documentation.html` localement. La vue des sources GitHub n’exécute pas la documentation HTML.

Utilisez le [suivi des problèmes](https://github.com/MrMybal/CyNRC/issues) pour les défauts confirmés et les signalements reproductibles.

[English](VERSION.md) · [README](README.fr.md)
