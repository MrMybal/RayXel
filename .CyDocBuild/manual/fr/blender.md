---
id: blender
title: Blender
description: Installer l’extension, prévisualiser la scène et rendre la caméra active.
section: RayXel
order: 4
sourceRevision: 2
---

## Installer l’extension {#install}

Utilisez Blender 4.3 ou ultérieur sous Windows x64. Téléchargez le [ZIP de l’extension 0.4.0](https://github.com/MrMybal/RayXel/releases/download/v0.2.0/RayXel-Blender-Win64.zip). Fermez les sessions RayXel et remplacez toute l’extension. L’export du monde nécessite le programme de rendu fourni avec cette version.

Pour recréer le ZIP après avoir [compilé le moteur](doc:overview#start), créez l’archive depuis la racine du projet avec Python 3.

```powershell
python scripts/package_plugins.py --blender
```

Dans **Édition → Préférences → Extensions**, utilisez **Installer depuis le disque** dans le menu en haut à droite. Sélectionnez `RayXel-Blender-Win64.zip` sans le décompresser, activez l’extension puis choisissez **RayXel** dans les propriétés de rendu.

## Rendre une vue caméra {#camera}

1. Sélectionnez une caméra perspective sans décentrement, avec des pixels carrés et sans région de rendu. Commencez avec un Principled BSDF simple et une lumière.
2. Passez en mode **Rendu** dans une vue perspective. Réduisez le pourcentage d’aperçu si la navigation ralentit. Chaque vue rendue dispose de sa propre session GPU.
3. Réglez la profondeur de champ dans les propriétés de rendu de RayXel. Choisissez l’objet cible ou la distance sur la caméra active. Le sélecteur RayXel pilote l’effet indépendamment de la case native de Blender.
4. Appuyez sur **F12** pour rendre la caméra active. Dans **Render Result**, choisissez **Image → Enregistrer sous**. Utilisez **Échap** pour interrompre le calcul.

L’extension lit les maillages évalués, les instances, les matériaux par face et les entrées simples des shaders. Si une texture manque, reliez son image directement à Base Color. Les graphes de nœuds complexes peuvent produire un résultat différent.

Pour éclairer la scène avec une HDRI, reliez une **Texture d’environnement** équirectangulaire directement à la couleur du nœud **Arrière-plan** du monde. Son intensité est reprise et un nœud **Mapping** peut la tourner autour de l’axe vertical. Les images de plus de 4096 pixels de large sont réduites à cette largeur. Toute autre configuration du monde, comme un ciel procédural ou une projection en boule miroir, éclaire la scène avec une couleur unie.

Vérifiez la luminosité des lampes en reprenant une ancienne scène. RayXel tient désormais compte de l’échelle des unités. Le verre reprend aussi la teinte de la couleur de base.
