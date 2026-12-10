# Classification de produits Rakuten — B1 et B2

## Préparation des données

Le socle commun a été vérifié avec Python 3.13. Depuis la racine du projet, en utilisant le venv existant :

```bash
source venv/bin/activate
python -m pip install -r requirements.txt
python -m src.data.prepare_manifest
```

Le script lit uniquement le corpus étiqueté : `data/X_train_update.csv`, `data/Y_train_CVw08PX.csv` et les JPEG extraits dans `data/images/image_train/`. Il joint les deux CSV sur leur première colonne (en-tête vide), sélectionne 20 000 produits au total en préservant les proportions des classes et vérifie que les JPEG retenus sont décodables.

Le résultat est `data/manifest.csv` : **14 000 produits d’entraînement, 3 000 de validation et 3 000 de test** (graine 42, [configuration](configs/preprocessing.json)). B1 et B2 doivent lire ce même fichier, sans refaire de découpage. Utiliser :

- `split` pour filtrer les trois ensembles ;
- `class_index` comme cible numérique (codes `prdtypecode` triés numériquement) ;
- `image_path`, relatif à `data/`, pour charger les images ;
- `row_id` pour retrouver la désignation et la description dans le CSV étiqueté.

Le manifeste est régénérable mais n’est pas versionné. Le jeu de test officiel non étiqueté n’est pas utilisé.

## Interface commune aux deux modules

Les scripts B1 et B2 chargent les partitions avec [`load_manifest`](src/data/manifest.py). Ils obtiennent les cibles et les chemins d’images depuis le manifeste ; le module NLP retrouve les textes par `row_id`.

Après prédiction, [`write_evaluation`](src/data/evaluation.py) prend une partition et les indices de classe prédits **dans le même ordre**. Utiliser un dossier de sortie distinct par modèle et partition (par exemple `data/results/nlp/tfidf/test/`). L’export contient l’accuracy et le F1 pondéré, le F1 et l’effectif par classe, les matrices de confusion brute et normalisée par classe vraie, ainsi que les prédictions par produit pour l’analyse d’erreurs. Les réglages se font sur la validation ; le test est réservé à la comparaison finale.

## B1 — Classification des images

Le [dataset B1](src/vision/data.py) charge uniquement les JPEG et les indices de classe, dans l’ordre du manifeste commun. Les images sont orientées selon les métadonnées EXIF puis converties en RGB. Pour la baseline ResNet-50, l’entraînement reçoit un recadrage modéré et de légères variations de luminosité et de contraste. La validation et le test utilisent le prétraitement déterministe des poids pré-entraînés, avec la même mise à l’échelle des pixels, la même normalisation et une sortie de 224 × 224 pixels.

```bash
python -m pip install -r requirements.txt
python -m src.vision.train --model resnet --evaluate-test
python -m src.vision.train --model deit --evaluate-test
```

Le ResNet-50 ajuste son dernier bloc résiduel et sa tête. [DeiT-Tiny](https://huggingface.co/facebook/deit-tiny-patch16-224), variante légère du ViT, ajuste ses deux derniers blocs, sa normalisation finale et sa tête. Il applique la même famille d’augmentations sur le train et le redimensionnement et la normalisation de son checkpoint à l’évaluation. Les [réglages ResNet](configs/vision_resnet.json) et [DeiT](configs/vision_deit.json) utilisent une époque sur tout le train et une entropie croisée pondérée. Le checkpoint est choisi au F1 pondéré de validation. Sans `--evaluate-test`, aucun score n’est produit sur le test. Sous macOS, les configurations chargent les images sans sous-processus pour éviter un échec de mémoire partagée de PyTorch.

Les résultats et checkpoints restent sous `data/results/vision/`. Pour reproduire les six cartes DeiT du rapport :

```bash
python -m src.vision.attention 7501 965 9371 23090 70051 9372
```

Le script accepte d’autres identifiants du test interne. Chaque sortie montre à gauche l’entrée du modèle et à droite le rollout du jeton de classification. Les couleurs sont normalisées par image : elles indiquent des zones relativement plus regardées, pas la cause de la prédiction.
