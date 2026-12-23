---
id: focus
title: Mise au point et bokeh
description: Déplacer le plan de netteté et comparer les flous physique et neuronal.
section: RayXel
parent: overview
order: 2
sourceRevision: 2
---

## Choisir le sujet {#target}

Ouvrez la scène Focus avec **Page bas**. Dans **Image → Profondeur de champ**, choisissez une cible ou une distance fixe. Commencez par le premier plan. Passez au sujet arrière sans bouger la caméra. Diminuez le nombre d’ouverture pour accentuer le flou et laissez l’historique se reconstruire après chaque changement.

```image
{"id":"focus","src":"assets/focus.png","alt":"Un pion vert net devant des pions noirs et dorés flous et des disques lumineux","controls":"minimal"}
```

## Choisir le calcul du flou {#modes}

- **Désactivé** conserve la netteté à toutes les distances. Utilisez cette vue comme référence.
- **Physique** échantillonne l’ouverture pendant le tracé. Le brut contient déjà le flou. Augmentez le nombre d’échantillons par pixel (spp) si les contours scintillent.
- **Temps réel** applique un flou selon la profondeur sur Combined. Comparez les silhouettes fines à la passe brute nette.
- **CyNDOF RT** traite l’image reconstruite. Chargez **Préréglages → CyNDOF-RT** pour ReSTIR PT avec CyNKP 2×. Ce mode fonctionne aussi avec CyNDL.
- **CyNDOF PT** utilise Wavefront à la résolution native. **Préréglages → CyNDOF-PT** démarre à 2 spp et désactive CyNKP, CyNFI, Cy3DGNE et OIDN. Le passage à ReSTIR ou à CyNDL remet l’effet en RT.

## Examiner le résultat {#inspect}

Utilisez **CyNDOF / diagnostic → Avant / après** pour comparer la référence à gauche et la reconstruction à droite. Dans **CyNDOF / optique**, essayez 1, 2 ou 4 échantillons de lentille en Full HD. La limite est de 2 en QHD et de 1 en 4K. CyNDOF est expérimental. Surveillez le bruit dans la zone nette et les halos autour du verre.
