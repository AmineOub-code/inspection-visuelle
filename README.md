# Inspection visuelle

**Un modèle qui n'a appris que sur des pièces bonnes repère un défaut et montre où il est.**

![La carte électronique est signalée : deux zones colorées tombent sur les deux défauts annotés à la main](docs/demo.jpg)

[Essayer dans le navigateur](https://ao-qbykf8letw.vercel.app/#projet-inspection) : vous pouvez rayer la pièce vous-même. Aucune image ne quitte votre machine.

## Le problème

Sur une ligne de production, les défauts sont rares et jamais identiques. Impossible de réunir mille exemples de chaque rayure pour entraîner un modèle classique. Un défaut qui passe coûte un retour client ; une bonne pièce rejetée coûte un contrôle à la main.

L'idée, connue sous le nom de PatchCore, est de retenir à quoi ressemblent des morceaux de pièces bonnes. Un morceau qui ne ressemble à aucun autre est suspect.

## Résultats

Jeu [VisA](https://github.com/amazon-science/spot-diff) : 12 objets, 2 162 photos de test. Le modèle apprend sur 300 photos de pièces bonnes par objet. Le seuil est réglé sur d'autres pièces bonnes, jamais sur le jeu de test.

- **888 défauts repérés sur 1 200**, avec 53 bonnes pièces rejetées sur 962.
- Quand un défaut est repéré, **il est montré au bon endroit 814 fois sur 888** (le point le plus suspect tombe sur le défaut, à 8 pixels près sur 512).
- Environ 0,3 seconde par photo sur une machine GitHub Actions, sans carte graphique.

<!-- objets -->

| Objet | Défauts vus | Bonnes pièces rejetées | Bien localisés | AUROC |
|---|---:|---:|---:|---:|
| Snack tube | 98 sur 100 | 3 sur 50 | 97 sur 98 | 0,996 |
| Carte électronique 4 | 97 sur 100 | 6 sur 101 | 93 sur 97 | 0,985 |
| Snack rond | 88 sur 100 | 3 sur 50 | 76 sur 88 | 0,979 |
| Chewing-gum | 95 sur 100 | 2 sur 50 | 93 sur 95 | 0,969 |
| Carte électronique 3 | 84 sur 100 | 10 sur 101 | 75 sur 84 | 0,953 |
| Carte électronique 1 | 84 sur 100 | 8 sur 100 | 79 sur 84 | 0,947 |
| Noix de cajou | 69 sur 100 | 1 sur 50 | 65 sur 69 | 0,938 |
| Bougies | 67 sur 100 | 5 sur 100 | 63 sur 67 | 0,935 |
| Carte électronique 2 | 79 sur 100 | 4 sur 100 | 71 sur 79 | 0,917 |
| Macaroni 1 | 56 sur 100 | 4 sur 100 | 40 sur 56 | 0,906 |
| Gélules | 44 sur 100 | 2 sur 60 | 37 sur 44 | 0,839 |
| Macaroni 2 | 27 sur 100 | 5 sur 100 | 25 sur 27 | 0,768 |

<!-- /objets -->

Le résultat dépend beaucoup de l'objet. Sur les gélules et un des deux jeux de macaronis, le modèle rate plus de la moitié des défauts : je ne le mettrais pas en service sur ces objets. La photo du haut de page montre un des objets les plus faciles.

## Ce qui casse ce genre de modèle en usine

J'ai refait le test en bougeant un peu l'atelier. La version simple, celle des tutoriels, a appris sur des photos parfaites : une image un peu floue lui fait rejeter 74 % des bonnes pièces. En apprenant aussi sur des photos perturbées, on descend à 21 %. C'est mieux, et encore trop pour une usine : la vraie réponse est de surveiller la netteté de la caméra.

<!-- atelier -->

| Ce qui change sur la ligne | Pièces bonnes seules | Avec variations simulées |
|---|---:|---:|
| rien | 6 % de bonnes rejetées, 24 % de défauts ratés | 6 % de bonnes rejetées, 26 % de défauts ratés |
| lumière -20 % | 7 % de bonnes rejetées, 22 % de défauts ratés | 7 % de bonnes rejetées, 24 % de défauts ratés |
| lumière +20 % | 15 % de bonnes rejetées, 19 % de défauts ratés | 9 % de bonnes rejetées, 23 % de défauts ratés |
| pièce tournée de 3° | 6 % de bonnes rejetées, 24 % de défauts ratés | 5 % de bonnes rejetées, 27 % de défauts ratés |
| pièce tournée de 8° | 35 % de bonnes rejetées, 20 % de défauts ratés | 29 % de bonnes rejetées, 24 % de défauts ratés |
| image un peu floue | 74 % de bonnes rejetées, 3 % de défauts ratés | 21 % de bonnes rejetées, 16 % de défauts ratés |

<!-- /atelier -->

Les photos perturbées ajoutées à l'apprentissage varient en lumière (± 15 %), en rotation (± 2°) et en netteté, et le seuil est réglé avec elles. Le test va plus loin que ces plages. Le prix à payer est de 2 points de défauts ratés en plus sur une photo normale.

**La rotation.** À 3°, elle ne change presque rien. À 8°, tout dépend de l'objet : les cartes électroniques sont rejetées 291 fois sur 402, les autres objets 43 fois sur 560. Sans doute parce que les cartes sont toujours posées droites à l'apprentissage ; je ne l'ai pas vérifié. Apprendre sur des photos perturbées n'y change pas grand-chose (257 sur 402). Il faut redresser la pièce avant de l'inspecter.

### Une erreur que j'ai corrigée

Ma première version annonçait que 3° de travers faisaient rejeter 89 % des bonnes pièces. C'était faux. Tourner une photo oblige à inventer ses coins, et mon simulateur les remplissait en étirant les bords. Le modèle signalait ces stries, à raison : elles n'existent sur aucune vraie pièce. Je mesurais mon simulateur.

Les coins inventés ne comptent plus, et chaque rotation a un témoin : la même pièce, droite, jugée sur les mêmes morceaux. À 3°, la vraie valeur est 6 %.

## Deux choix, mesurés

<!-- choix -->

| Version (sans variations) | Défauts repérés | Bonnes pièces rejetées | Temps par photo |
|---|---:|---:|---:|
| ResNet-18, photo en 256 pixels | 685 sur 1 200 | 67 sur 962 | 0,1 s |
| WideResNet-50, photo en 256 pixels | 521 sur 1 200 | 50 sur 962 | 0,4 s |
| WideResNet-50, photo en 512 pixels | 830 sur 1 200 | 51 sur 962 | 1,3 s |
| **ResNet-18, photo en 512 pixels** | 915 sur 1 200 | 54 sur 962 | 0,3 s |

<!-- /choix -->

Dans mon montage, une image plus fine compte plus qu'un réseau plus gros. Le résultat du gros réseau me surprend : les articles lui donnent de meilleurs scores, avec d'autres réglages et plus de photos. Je ne conclus donc pas qu'il est moins bon en général. La taille 512 a été retenue après ces mesures : le gain réel sur d'autres objets peut être un peu plus faible.

## Comment ça marche

1. Un ResNet-18 pré-entraîné sur ImageNet, jamais ré-entraîné, décrit chaque photo par 64 × 64 morceaux.
2. On garde 3 000 morceaux de pièces bonnes, choisis pour être les plus variés possible.
3. Pour une nouvelle photo, chaque morceau cherche son plus proche voisin. La note de la pièce est celle du morceau le plus étrange.
4. Au-dessus du seuil, la pièce part en contrôle humain.

La démo utilise le même fichier ONNX, avec des photos compressées et une banque arrondie à 8 bits. Vérifié dans Chromium sur ses 155 photos (`outils/verifier_navigateur.mjs`) : écart de note médian de 0,007, maximal de 0,047, et 6 verdicts différents. Cinq de ces photos sont très proches du seuil ; la sixième, un snack rond, est celle du plus grand écart.

## Refaire les mesures

```bash
pip install -e ".[dev]"
pytest -q && node --test tests/*.test.js
python -m inspection.evaluer pcb4      # télécharge 1,8 Go, garde un seul objet, environ 20 minutes
python -m inspection.tableau           # met à jour les tableaux de cette page
cd demo && python -m http.server       # puis ouvrir http://localhost:8000
```

Le calcul complet se lance à la main dans GitHub Actions (`.github/workflows/mesures.yml`). Le réseau exporté est déjà dans `modele/` ; `modele/exporter.py` le recrée avec PyTorch.

## Limites

- Les perturbations d'atelier sont simulées. Une vraie caméra apporte d'autres surprises : reflets, poussière, usure.
- Le jeu de test contient environ une pièce défectueuse sur deux. En usine, c'est plutôt une sur cent ; la démo laisse régler ce taux et les coûts.
- 300 photos par objet, un seul tirage au sort, aucun autre nombre essayé : pas d'intervalle de confiance.
- Le jeu de test a servi à comparer mes versions. Il n'a jamais servi à régler un seuil.
- Mes scores ne se comparent pas directement à ceux des articles : moins de photos d'apprentissage et un réseau plus petit.

## Crédits

Photos : VisA, Zou et al., *SPot-the-Difference Self-Supervised Pre-training for Anomaly Detection and Segmentation*, ECCV 2022, Amazon, [licence CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.fr). Les photos de la démo sont redimensionnées et compressées.
Méthode : PatchCore, Roth et al., *Towards Total Recall in Industrial Anomaly Detection*, CVPR 2022. Code réécrit ici.
Réseau pré-entraîné : torchvision, licence BSD-3. Moteur du navigateur : ONNX Runtime Web, Microsoft, licence MIT. Textes complets dans [LICENCES-TIERS.md](LICENCES-TIERS.md).

Projet développé par Amine Oubraim avec des assistants IA. Mon code est sous licence MIT ; les photos, les contours des défauts et le réseau pré-entraîné gardent leur propre licence.
