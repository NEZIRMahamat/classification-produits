# Classification multimodale de produits e-commerce - Rakuten

## Environnement et sources

- Environnement vérifié : Python 3.13 · scikit-learn 1.10.0.
- Modèles profonds : PyTorch 2.8.0 · Torchvision 0.23.0 · Transformers 4.57.6.
- Données : [Challenge Data ENS — Rakuten France](https://challengedata.ens.fr/challenges/35).
- Poids pré-entraînés : ResNet-50 (Torchvision, ImageNet-1K V2), [DeiT-Tiny](https://huggingface.co/facebook/deit-tiny-patch16-224) (Meta) et [CamemBERT-base](https://huggingface.co/almanach/camembert-base) (ALMAnaCH).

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

## B1 - Computer Vision : Classification des produits à partir des images

Le [dataset B1](src/vision/data.py) charge uniquement les JPEG et les indices de classe, dans l’ordre du manifeste commun. Les images sont orientées selon les métadonnées EXIF puis converties en RGB. Pour la baseline ResNet-50, l’entraînement reçoit un recadrage modéré et de légères variations de luminosité et de contraste. La validation et le test utilisent le prétraitement déterministe des poids pré-entraînés, avec la même mise à l’échelle des pixels, la même normalisation et une sortie de 224 × 224 pixels.

```bash
python -m src.vision.train --model resnet --evaluate-test
python -m src.vision.train --model deit --evaluate-test
```

Le ResNet-50 ajuste son dernier bloc résiduel et sa tête. [DeiT-Tiny](https://huggingface.co/facebook/deit-tiny-patch16-224), variante légère du ViT, ajuste ses deux derniers blocs, sa normalisation finale et sa tête. Il applique la même famille d’augmentations sur le train et le redimensionnement et la normalisation de son checkpoint à l’évaluation. Les [réglages ResNet](configs/vision_resnet.json) et [DeiT](configs/vision_deit.json) utilisent une époque sur tout le train et une entropie croisée pondérée. Le checkpoint est choisi au F1 pondéré de validation. Sans `--evaluate-test`, aucun score n’est produit sur le test. Sous macOS, les configurations chargent les images sans sous-processus pour éviter un échec de mémoire partagée de PyTorch.

Les résultats et checkpoints restent sous `data/results/vision/`. Pour reproduire les six cartes DeiT du rapport :

```bash
python -m src.vision.attention 7501 965 9371 23090 70051 9372
```

Le script accepte d’autres identifiants du test interne. Chaque sortie montre à gauche l’entrée du modèle et à droite le rollout du jeton de classification. Les couleurs sont normalisées par image : elles indiquent des zones relativement plus regardées, pas la cause de la prédiction.

## B2 - NLP : Classification des produits à partir du texte

### Baseline TF-IDF et régression logistique

```bash
python -m src.nlp.train_baseline
# Une fois les réglages fixés :
python -m src.nlp.train_baseline --evaluate-test
```

Le nettoyage retire le HTML, décode les entités et normalise Unicode (NFKC) et les espaces. La désignation suffit si la description est vide ; une fiche entièrement vide reste dans sa partition. Le vocabulaire et l’IDF sont ajustés sur le train seulement. La régression logistique utilise des poids inverses aux fréquences des classes du train. Les [réglages](configs/nlp_baseline.json) sont fixés avant l’évaluation du test.

Le dossier local `data/results/nlp/tfidf/` reçoit le modèle ajusté, les scores par partition et les termes aux coefficients positifs les plus élevés par classe (`top_terms.csv`).

### Fine-tuning de CamemBERT

```bash
python -m src.nlp.train_camembert --smoke
# Entraînement reproductible et évaluation finale :
python -m src.nlp.train_camembert --evaluate-test
```

Le premier lancement télécharge une révision épinglée de [CamemBERT-base](https://huggingface.co/almanach/camembert-base), pré-entraîné sur du texte français. Le fine-tuning utilise les 14 000 produits du train. Le [protocole par défaut](configs/nlp_camembert.json) gèle les embeddings et les dix premiers blocs, et ajuste les deux derniers blocs et la tête à 27 classes pendant une époque. L’entropie croisée est pondérée à l’inverse des fréquences calculées sur le train. Le script utilise CUDA ou MPS si disponible, sinon le CPU ; `--device` permet de choisir explicitement. PyTorch 2.8.0 a été vérifié sur macOS 14 (Apple M1).

La désignation est prioritaire : la description ne remplit que le budget restant sur les 96 jetons, jetons spéciaux compris. Le padding est dynamique par lots de longueurs proches. `run.json` consigne les longueurs et taux de troncature du train, les poids de classes et les scores de validation. Le checkpoint est choisi au meilleur F1 pondéré de validation, puis le test est évalué si demandé.

Les résultats complets et le checkpoint restent dans `data/results/nlp/camembert/`. Le mode `--smoke` vérifie le pipeline sur quelques produits et écrit séparément dans `data/results/nlp/camembert_smoke/` : ses scores ne constituent pas une évaluation du modèle.

## Tests unitaires

```bash
python -m unittest discover -s tests -v
```

Les tests utilisent des exemples synthétiques : ils ne nécessitent ni les données Rakuten, ni GPU, ni téléchargement de modèles.

## Rapports

- [B1 - Computer Vision (PDF)](reports/B1_Vision.pdf)
- [B2 - NLP (PDF)](reports/B2_NLP.pdf)

Les figures sont intégrées aux PDF : matrices de confusion pour les deux modules, vignettes d’erreurs et cartes d’attention pour B1.
