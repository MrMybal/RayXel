---
id: pipelines
title: Comparer les modes de rendu
description: Choisir un pipeline, régler ses modules et lire les compteurs de performances.
section: RayXel
parent: overview
order: 1
sourceRevision: 3
---

## Choisir un point de départ {#choose}

| Objectif | Point de départ | Ce qu’il faut observer |
| --- | --- | --- |
| Image fixe | **Préréglages**, puis **Équilibré** ou **Qualité** | Wavefront accumule les échantillons. Laissez la caméra immobile avant de juger le résultat d’OIDN. |
| Explorer la lumière | **Rendu**, puis ReSTIR DI/GI ou ReSTIR PT | Comparez la première image à la vue stabilisée. Les deux modes réutilisent des échantillons entre pixels et entre images. |
| Essayer une représentation neuronale de la scène | `RayXel-CyNDL-Jeu.cmd` | Observez l’évolution de la lumière pendant la mise à jour des sondes. Réglez le nombre d’échantillons dans **CyNDL**. |
| Évaluer les caches neuronaux | **Préréglages → Neural-Lab** | Testez un module à la fois avec le même cadrage sous Wavefront. |

Un preset charge des réglages par défaut. Un mod est un fichier texte `.rxmod` qui sélectionne un preset et remplace certains de ses réglages. Chargez d’abord le preset, ajustez **Modules neuronaux** et **Débruitage**, puis utilisez **Préréglages → Enregistrer les réglages actuels** pour garder le résultat. Une entrée grisée indique une incompatibilité ou une dépendance manquante.

## Éclairer une scène avec une HDRI {#hdri}

Avec un [monde Blender](doc:blender#camera) très contrasté, Wavefront, ReSTIR PT et ReSTIR DI/GI échantillonnent directement les zones lumineuses comme le soleil. Comparez les ombres à nombre d’échantillons égal. Le bruit peut diminuer au prix d’un temps de calcul par image plus long, surtout avec ReSTIR PT. Les ciels peu contrastés évitent ce calcul. Pour la lumière qui traverse une surface fine, comparez DI/GI à Wavefront car DI/GI peut encore paraître plus sombre.

## Comparer la même image {#compare}

Lancez `RayXel-Live.cmd` pour essayer ReSTIR PT avec CyNKP. **Tab** place le brut à gauche et le résultat traité à droite. Faites glisser le séparateur avec le bouton droit. **F7** affiche le brut et **1** le résultat traité. En reconstruction 2×, la grille tracée a la moitié de la résolution affichée sur chaque axe.

Utilisez **K** pour activer CyNKP, **M** pour son mode rapide et **U** pour la reconstruction 2× si disponible. Cy3DGNE renforce les détails. CyNFI insère des images intermédiaires pendant la lecture. Quittez la vue séparée pour les voir.

Le menu **Affichage** montre les passes de lumière et de surface. **Image** règle le rendu des tons et l’exposition. Ces changements s’appliquent tout de suite, même en pause, et ne relancent pas une image terminée.

## Essayer les modèles déjà appris {#learned}

**CyNDL → Départ du profil Jeu** choisit entre un réseau vierge, un décodeur appris sur d’autres scènes et les poids fournis pour Sponza et Jungle. La correction par des chemins tracés rapproche l’image du path tracing, avec plus de rayons par image.

La scène **Matériaux neuronaux** montre un vernis automobile, un velours, un métal brossé et un tissage CyNM. Affichez-la avec **Path tracing progressif**. ReSTIR et CyNDL remplacent ces matériaux par une approximation OpenPBR.

## Lire la barre de titre {#time}

**F11** affiche ou masque les compteurs. Les millisecondes mesurent une étape de rendu, traitements compris. Les FPS comptent les images présentées, attentes comprises. Avec CyNFI, la cadence entre parenthèses compte les images calculées. **F9** active ou retire la limite de 30 rendus par seconde. **Espace** met en pause. Une image fixe terminée affiche le temps total et zéro FPS au repos.

Conservez le cadrage, la résolution et le nombre d’échantillons. Fermez les autres tâches qui utilisent le GPU avant de comparer les temps. Un changement de réglage peut réinitialiser l’historique temporel.
