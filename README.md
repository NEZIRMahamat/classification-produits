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

## B2 — Baseline TF-IDF et régression logistique

```bash
python -m src.nlp.train_baseline
# Une fois les réglages fixés :
python -m src.nlp.train_baseline --evaluate-test
```

Le nettoyage retire le HTML, décode les entités et normalise Unicode (NFKC) et les espaces. La désignation suffit si la description est vide ; une fiche entièrement vide reste dans sa partition. Le vocabulaire et l’IDF sont ajustés sur le train seulement. La régression logistique utilise des poids inverses aux fréquences des classes du train. Les [réglages](configs/nlp_baseline.json) sont fixés avant l’évaluation du test.

Le dossier local `data/results/nlp/tfidf/` reçoit le modèle ajusté, les scores par partition et les termes aux coefficients positifs les plus élevés par classe (`top_terms.csv`).
