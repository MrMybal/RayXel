# Contrat CyNDOF 0.1.0

## CPU

Inclure `<cyndof/core/session.hpp>` et lier `cyndof::core`. Une session par vue et par œil, utilisée en série. L’hôte reste propriétaire des entrées jusqu’au retour. Résultat distinct, en RVB linéaire pré-exposé, diagnostics sur la grille d’entrée. L’appelant peut conserver le résultat pour les redessins. Appeler seulement sur les images réelles et réinitialiser après une coupe. Une image répétée ne remplace pas l’historique, sa reconstruction spatiale peut différer du premier passage.

```cpp
using namespace cyndof;
std::vector<RGB> hdr(17 * 11, {2.f, .2f, .4f});
std::vector<Guide> guide(hdr.size(), Guide{4.f});
CpuSession session;
if (!session.load("models/rt.cnd", Mode::Realtime)) return 1;
Inputs input{{17, 11}, LensParams{}, Mode::Realtime, guide, hdr};
input.frame.strict = true;
auto output = session.process(input, true);
```

- **Grille** en haut à gauche. Z axial en mètres, 0 indisponible, infini positif pour le ciel. Dans RayXel, un rayon centré à la distance t donne z = t / √(1+x²+y²), x et y étant les pentes. Wavefront mémorise le cosinus du rayon après décalage sur le plan de lentille, puis le multiplie par la distance du premier impact.
- **Optique** en mètres et radians. Rayon signé `a H (1/s − 1/z) / (2 tan(F/2))`, négatif en avant. Ouverture nulle et mode Off rendent la grille d’entrée inchangée. Le polygone régulier conserve le rayon circonscrit. La rotation définit la normale de la première arête. Devant le point, la forme est tournée d’un demi-tour, ce qui se voit avec un nombre impair de lames. Les poids ont uniquement vu le cercle.
- **Guides** avec `uv_précédent = uv_courant + motion`, hors jitter. Les jitters sont en pixels. Mettre `reliable=false` sur les matières incertaines. Profondeur relative à 3 %, normale à 0,9, identifiant, cohérence lumineuse, pré-exposition, signe et écart de rayon inférieur à un pixel déterminent l’acceptation. Le clamp CPU utilise le voisinage 3 × 3 compatible. En Realtime, la visibilité centrale est contrôlée avant de reprojeter séparément le proche et le lointain selon le mouvement d’un contributeur dominant par couche. L’historique est interpolé entre les pixels compatibles, en Catmull-Rom ou en bilinéaire si l’un des seize manque. Une couche Realtime nette (rayon ≤ 0,5 px) n’en a pas. Les deux poids figurent dans `nearHistory` et `farHistory`. Un seul guide par pixel limite cette estimation. En PT, l’historique porte sur la réduction symétrique complète. Les interpolations n’alimentent pas la session.
- **Échantillons** en tableau dense, plage [pixel × spp, (pixel+1) × spp[. Le sous-pixel est local dans [0,1]², les coordonnées de lentille dans le disque unité. La radiance est déjà pondérée par la PDF du chemin. Poids statistique positif, 1 pour chaque tirage RayXel. Z strictement positif, infini pour le ciel. Les indices sont uniques au sein du pixel. Une donnée absente, invalide ou dupliquée invalide le lot. Pour du HDR seul, revenir au physique ou utiliser Realtime si la source est nette.
- **Capacité** de 8 400 000 entrées d’inférence ou pixels de sortie, dimension ≤ 16 384 par axe, rayon CPU ≤ 64 px. À 4 spp, la limite inclut le 1080p. Le CPU privilégie la référence et peut consommer plus de 1 Gio. Les compteurs de mémoire couvrent les principaux vecteurs du filtre, hors entrées, sortie, allocations internes CyNNL et capacité de l’allocateur. La sortie de taille distincte emploie le plus proche voisin. L’expérience guidée à demi-résolution reste dans l’outil de comparaison.
- **Erreur** par exception standard sur une entrée invalide. `load` renvoie false et purge modèle et historique si le chargement échoue. `process` renvoie alors le témoin et sa raison, sauf en mode strict. Les poids CyNNL sont figés et appliqués en FP32, sans EMA.

## Vulkan 1.3 et Slang

Lier `cyndof::vk`, inclure `<cyndof/vk/session.hpp>`. L’hôte crée le pipeline compute avec `Resolve.spv`, entrée `csResolve`, sans descripteur, 84 octets de push constants compute (`VkSession::pushBytes`), adressage physique 64 bits, scalar block layout, fonctions Volk globales chargées ou table `VolkDeviceTable` passée au constructeur. Le modèle brut correspond à `loadModel(path, mode).mlpMasterParams()` à copier pendant que le réseau est vivant. Les matrices sont en ordre sortie × entrée suivies des biais.

```cpp
// Les Binding contiennent une adresse Vulkan et une taille en octets.
cyndof::VkSession session(pipeline, layout, 2);
cyndof::VkFrame frame{w, h, 0, lens, hdrAndZ, destination, model, {}, 32};
session.beginFrame(slot);
session.record(cmd, frame);
```

Chaque slot doit être libéré par sa clôture. L’hôte possède et garde en vie périphérique, file, commande, pipeline, modèle et buffers jusqu’à la fin du travail GPU. Aucun alias, adresses alignées sur 8 octets au minimum, usage STORAGE_BUFFER et SHADER_DEVICE_ADDRESS. Source float4 RVB et Z axial par pixel, 0 indisponible et +infini pour le ciel comme sur le CPU, sortie float4 RVB et couverture. Pour PT, la source contient la moyenne du même lot et la profondeur guide, avec un buffer de LensSample de 40 octets et spp ∈ {1,2,4}. Le chemin spatial fusionne le MLP CyNNL exporté avec le filtrage. Modèle nul et largeur nulle donnent le témoin. Pour une ouverture nulle, utiliser directement la source, aucune copie enregistrée. Aucune allocation temporaire explicite du shader autonome.

`VkFrame::work` est une mémoire de travail facultative de `workBytes()` octets, écrite uniquement par le GPU, une par image en vol ou partagée sur une même file. `record` ajoute alors ses propres étapes et barrières avec le même pipeline : flou proche maximal par tuile de 8 × 8, propagation aux tuiles atteintes, puis résolution. Un pixel lit seulement les voisins qui peuvent l’atteindre et une image nette ne coûte presque rien. Jusqu’à `exactRadius` (8 px par défaut) le résultat est identique au parcours complet. Au-delà, le filtre lit des blocs de 2 × 2 pixels, puis de 4 × 4 à partir du double de ce rayon. Un point lumineux garde son énergie mais peut se décaler de 1,5 pixel au plus par axe. `exactRadius ≥ lens.cap` rend tout exact et réduit la mémoire aux tuiles. Sans mémoire de travail, tous les voisins jusqu’au plafond sont lus, comme en 0.1.0. Elle est ignorée avec des tirages.

 Le chemin par buffers séparés `VkSession::infer` permet aussi d’appeler `VkNetwork::recordInfer` avec un réseau déjà configuré, un appel par slot et image. Respecter les limites et alignements CyNNL.

Avant le dispatch, rendre visibles les écritures de transfert ou de calcul aux lectures compute. Après le dispatch, publier les écritures shader pour la passe suivante ou pour la copie de lecture. Les textures bindless de RayXel sont en GENERAL. Les transitions de Cyveyl relèvent du graphe. Seul RayXel intègre une version temporelle GPU avec un double tampon de guides et de couleurs. Elle conserve une couleur composée avec la normale et la distance du guide central. Le clamp GPU local diffère du clamp CPU et la désocclusion ne dispose pas d’un ID de matière GPU. Le test `gpu` compare `Resolve.slang` à `CpuSession` : profondeurs nulle, infinie, très proche et en pente autour du point, 0 et 3 à 7 lames, bords d’image, 1, 2 et 4 tirages, avec et sans modèle. L’écart reste sous 2 % de la tolérance 1e-4 + 1e-3 × |référence|. La parité des intégrations reste à mesurer.

## Données et modèles

CNF1 little endian. L’en-tête de 84 octets dans src/data.cpp contient dimensions, vue, image, spp, scène, graine, rebonds, drapeaux, exposition, lentille et jitters. Suivent le brut RGB32F, les échantillons, puis selon les drapeaux le net, la cible et les guides. Le mini-lot se régénère à la demande. Les valeurs de scène et de graine internes de l’export RayXel ne décrivent pas une pose complète. Conserver la commande, la révision et les paramètres de caméra avec la capture. L’outil d’entraînement actuel utilise uniquement les paires synthétiques.

CNDF v1. En-tête de six entiers 32 bits puis paramètres FP32. Mode, largeur, nombre, intégrité des valeurs et longueur sont contrôlés. Les empreintes de livraison SHA-256 sont publiées à part. Les 8 entrées et les 3 sorties sont décrites dans les manifestes des modèles.

Pour la perte on applique ρ(x) = √(x² + 10⁻⁶) − 0,001 après composition de la couleur. La MAE robuste en log1p a un poids 1. Les silhouettes reçoivent 0,5 de plus. L’écart linéaire divisé par 1 + cible pèse 0,15 pour conserver une sensibilité aux hautes lumières. Après 90 pas, la différence de résidus consécutifs pèse 0,2 là où la reprojection analytique est valide. Le passé est détaché. Ces poids sont exploratoires. Les gradients externes sont appliqués par trainStepFromOutputGrad.

Le mélange de filtrage analytique et de correction locale s’inspire des problèmes de discontinuité de [BokehMe](https://openaccess.thecvf.com/content/CVPR2022/papers/Peng_BokehMe_When_Neural_Rendering_Meets_Classical_Rendering_CVPR_2022_paper.pdf). La réduction symétrique reprend la contrainte d’ordre arbitraire étudiée par [Gharbi et al.](https://groups.csail.mit.edu/graphics/rendernet/). Les implémentations, les données et les poids de ces auteurs ne sont pas repris.
