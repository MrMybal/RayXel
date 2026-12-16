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

## Limites actuelles

- CyNNL 0.4.0 ou plus récent est obligatoire, en dépôt source voisin (par défaut) ou en paquet installé (`CYNRC_USE_INSTALLED_CYNNL=ON`). CyNRC ne fournit pas encore lui-même de paquet install/export.
- Les chemins Vulkan dépendent du pilote, des fonctions activées par l’hôte et du backend CyNNL choisi. Les vecteurs coopératifs sont optionnels ; le programme inline CoopVec est gros et lent à construire par le pilote sans cache de pipelines.
- Les shaders inline lisent les tampons d’entraînement vivants de CyNNL (contrat inline CyNNL) : ni copie ni synchronisation au-delà d’une barrière après l’entraînement.
- L’hôte gère le rendu, la durée de vie des ressources, la soumission des files et la synchronisation avec ses passes et images en vol.
- Les mesures de performance et de qualité décrivent la charge fournie, sans couvrir toutes les scènes ni tous les GPU.
- Téléchargez le dépôt complet puis ouvrez `Documentation/Documentation.html` localement. La vue des sources GitHub n’exécute pas la documentation HTML.

Utilisez le [suivi des problèmes](https://github.com/MrMybal/CyNRC/issues) pour les défauts confirmés et les signalements reproductibles.

[English](VERSION.md) · [README](README.fr.md)
