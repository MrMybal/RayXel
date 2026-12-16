# Versions de RayXel

[English](VERSION.md) · [Français](VERSION.fr.md) · [README](README.fr.md)

## Moteur 0.1.0

Cette première publication des sources regroupe le moteur Vulkan, la visionneuse interactive, le rendu en ligne de commande et l’interface C. Choisissez Wavefront, ReSTIR DI/GI, ReSTIR PT ou CyNDL dans la visionneuse. Le [manuel](Documentation/Documentation.html#/fr/overview) décrit les commandes de caméra, les exports et l’installation des plugins.

## Plugins d’éditeur 0.3.0

L’[extension Blender](plugins/blender/rayxel) prend en charge les rendus caméra et la vue 3D. Le [plugin Unreal](plugins/unreal/RayXel) propose un panneau interactif dans l’éditeur. Les deux utilisent un processus distinct sous Windows x64. Créez les archives pour l’installation cible avec le [guide des plugins](plugins/README.md).

## Limites connues

- La passerelle Blender exige une caméra perspective sans décentrement et gère une partie des matériaux. Unreal affiche les géométries statiques visibles dans l’éditeur. Le rendu du jeu et Movie Render Queue restent inchangés.
- [CyNDOF 0.1.0](vendor/cyndof/README.fr.md) est expérimental. À faible échantillonnage, la zone nette peut garder du bruit. Le mode PT accepte au maximum deux échantillons de lentille en QHD et un en 4K.
- Neural-Lab peut modifier l’aspect du verre et du métal. Comparez le même cadrage avec Wavefront avant de retenir le résultat pour une image finale.
