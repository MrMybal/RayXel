# Versions de RayXel

[English](VERSION.md) · [Français](VERSION.fr.md) · [README](README.fr.md)

## Moteur 0.2.0

- [Installeur et édition portable Windows x64](https://github.com/MrMybal/RayXel/releases/tag/v0.2.0) avec la visionneuse, le rendu en ligne de commande, le manuel hors ligne et les mises à jour depuis **Aide → Rechercher des mises à jour**.
- Wavefront, ReSTIR PT et DI/GI ciblent les zones lumineuses des HDRI. Les ciels très contrastés peuvent allonger le calcul d’une image. DI/GI peut encore sous-estimer la lumière derrière une surface fine.
- Le choix des lumières tient compte de leur contribution estimée. La transparence et les caustiques respectent les matériaux par triangle. Les lumières double face produisent des caustiques des deux côtés.
- La visionneuse adapte l’image terminée à la taille de la fenêtre et signale les erreurs d’EXR et de débruitage. L’API C ajoute `rxContextSetSceneBounds` pour les grandes scènes.

### Autres évolutions depuis la 0.1.0

- Bibliothèques Cy mises à jour. Les commits copiés figurent dans [vendor/VERSIONS.txt](vendor/VERSIONS.txt) et `scripts/sync_vendor.py` refait la copie.
- Matériaux neuronaux CyNM en path tracing Wavefront, avec la scène **Matériaux neuronaux**.
- CyNDL Jeu démarre avec des poids appris et peut corriger l’image avec des chemins tracés (`ndl_start`, `ndl_correction`).
- ReSTIR DI/GI ne noircit plus les contacts et le bas des sphères. Son éclairage direct et son premier rebond restent plus sombres que le path tracing de 0,8 à 1,5 % sur la scène de test.
- Menu de la visionneuse réorganisé, avec les passes, le rendu des tons, l’exposition et les rebonds. Changer l’affichage ne relance plus une image terminée.
- EXR compressés sans perte. Le manifeste Cryptomatte contient les identifiants réellement écrits.
- L’interface C renvoie une erreur pour les paramètres invalides et propose `RX_TONEMAP_FILMIC`.
- Un programme peut ouvrir plusieurs contextes RayXel à la fois. Avant, il plantait si un seul des deux activait la validation Vulkan.
- Blender exporte la bonne géométrie pour les collections instanciées et n’éclaircit plus les textures sRGB.

## Blender 0.4.0 et Unreal 0.6.4

- L’[extension Blender](plugins/blender/rayxel) exporte l’image du monde, son intensité et sa rotation en Z. La puissance des lampes suit l’échelle de la scène. Remplacez tout le ZIP pour que le processus de rendu reconnaisse le nouvel enregistrement RXS 26.
- Le [plugin Unreal](plugins/unreal/RayXel) recalcule les terrains modifiés, signale les échecs d’enregistrement et nettoie les anciennes scènes temporaires. Au-delà de 16 instances, il évite de calculer les matériaux pour chaque placement. Consultez le [guide des plugins](plugins/README.md).

## Limites connues

- La passerelle Blender exige une caméra perspective sans décentrement et gère une partie des matériaux. Unreal prévisualise le niveau dans l’éditeur. Le rendu du jeu et Movie Render Queue restent inchangés.
- [CyNDOF 0.1.0](vendor/cyndof/README.fr.md) est expérimental. À faible échantillonnage, la zone nette peut garder du bruit. Le mode PT accepte au maximum deux échantillons de lentille en QHD et un en 4K.
- Le mode ReSTIR DI/GI calcule un seul rebond indirect. Le réseau de Cy3DGNE colore les zones sombres et reste désactivé dans Neural-Lab.
- Neural-Lab peut modifier l’aspect du verre et du métal. Comparez le même cadrage avec Wavefront avant de retenir le résultat pour une image finale.
