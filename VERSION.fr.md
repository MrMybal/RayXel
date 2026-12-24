# Versions de RayXel

[English](VERSION.md) · [Français](VERSION.fr.md) · [README](README.fr.md)

## Moteur 0.1.0

Cette première publication des sources regroupe le moteur Vulkan, la visionneuse interactive, le rendu en ligne de commande et l’interface C. Choisissez Wavefront, ReSTIR DI/GI, ReSTIR PT ou CyNDL dans la visionneuse. Le [manuel](Documentation/Documentation.html#/fr/overview) décrit les commandes de caméra, les exports et l’installation des plugins.

### Depuis la première publication

- Bibliothèques Cy mises à jour. Les commits copiés figurent dans [vendor/VERSIONS.txt](vendor/VERSIONS.txt) et `scripts/sync_vendor.py` refait la copie.
- Matériaux neuronaux CyNM en path tracing Wavefront, avec la scène **Matériaux neuronaux**.
- CyNDL Jeu démarre avec des poids appris et peut corriger l’image avec des chemins tracés (`ndl_start`, `ndl_correction`).
- ReSTIR DI/GI ne noircit plus les contacts et le bas des sphères. Son éclairage direct et son premier rebond restent plus sombres que le path tracing de 0,8 à 1,5 % sur la scène de test.
- Menu de la visionneuse réorganisé, avec les passes, le rendu des tons, l’exposition et les rebonds. Changer l’affichage ne relance plus une image terminée.
- EXR compressés sans perte. Le manifeste Cryptomatte contient les identifiants réellement écrits.
- L’interface C renvoie une erreur pour les paramètres invalides et propose `RX_TONEMAP_FILMIC`.
- Un programme peut ouvrir plusieurs contextes RayXel à la fois. Avant, il plantait si un seul des deux activait la validation Vulkan.
- Blender exporte la bonne géométrie pour les collections instanciées et n’éclaircit plus les textures sRGB.

## Plugins d’éditeur 0.3.0

L’[extension Blender](plugins/blender/rayxel) prend en charge les rendus caméra et la vue 3D. Le [plugin Unreal](plugins/unreal/RayXel) propose un panneau interactif dans l’éditeur. Les deux utilisent un processus distinct sous Windows x64. Créez les archives pour l’installation cible avec le [guide des plugins](plugins/README.md).

## Limites connues

- La passerelle Blender exige une caméra perspective sans décentrement et gère une partie des matériaux. Unreal affiche les géométries statiques visibles dans l’éditeur. Le rendu du jeu et Movie Render Queue restent inchangés.
- [CyNDOF 0.1.0](vendor/cyndof/README.fr.md) est expérimental. À faible échantillonnage, la zone nette peut garder du bruit. Le mode PT accepte au maximum deux échantillons de lentille en QHD et un en 4K.
- Le mode ReSTIR DI/GI calcule un seul rebond indirect. Le réseau de Cy3DGNE colore les zones sombres et reste désactivé dans Neural-Lab.
- Neural-Lab peut modifier l’aspect du verre et du métal. Comparez le même cadrage avec Wavefront avant de retenir le résultat pour une image finale.
