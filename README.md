# Bank Marketing – Cibler les clients pour une campagne de dépôt à terme

Modèle de classement des clients selon leur probabilité de souscrire un dépôt à terme, avec une application Streamlit pour scorer des clients à partir d'un fichier Excel ou d'une saisie manuelle.

## Question métier

Une banque ne peut appeler qu'une partie de ses clients. Comment les classer pour trouver un maximum de souscripteurs avec un nombre d'appels limité ?

Le critère de réussite est le **rappel au budget d'appels**: la part des souscripteurs trouvés parmi les k premiers clients du classement. Le budget de référence est de 1 000 appels pour un jeu de test de 2 233 clients.

## Résultat principal

Modèle retenu: **HistGradientBoosting** (scikit-learn).

| Indicateur (jeu de test) | Valeur |
|---|---|
| Rappel avec 1 000 appels | 68,1 % (intervalle bootstrap à 95 % : 66,2 – 70,3 %) |
| Souscripteurs trouvés avec 1 000 appels | environ 720 sur environ 1 060 |
| Référence: appels au hasard | environ 475 souscripteurs avec 1 000 appels |

Le modèle trouve donc environ 1,5 fois plus de souscripteurs qu'un appel au hasard, avec le même nombre d'appels. Les chiffres viennent d'une exécution du notebook `modeling.ipynb` du 29 décembre 2026.

## Données

- Fichier: `src/data/bank.csv`, plus de 11 000 clients. La source d'origine est à préciser.
- Cible: `deposit` (oui/non). Le taux de souscription est d'environ 47 %, bien plus élevé que dans une campagne réelle. Les métriques absolues (précision, rappel) ne sont donc pas transposables telles quelles.
- La modalité `unknown` joue le rôle de valeur manquante. Pour `poutcome`, elle est remplacée par `no_previous` (jamais contacté) ou `other`. Pour `education`, elle devient manquante et est imputée par KNN dans le pipeline.

## Méthode

1. **Exploration** (`src/notebooks/exploration.ipynb`): description des variables, valeurs manquantes, comportement de la banque, corrélations de Spearman, valeurs atypiques (règle de Tukey), tests statistiques.
2. **Préparation** (`prepare()` dans `src/bank_compaign/transformers.py`), partagée par l'entraînement et l'application: variables binaires en 0/1, `education` en ordinal, one-hot pour `job`, `marital`, `contact`, `poutcome`, transformation logarithmique signée de `balance`, `pdays = -1` remplacé par 999.
3. **Variables exclues:** `duration` (connue seulement après l'appel), `campaign` (compte l'appel en cours), `day` et `month`.
4. **Modélisation** (`src/notebooks/modeling.ipynb`): LogisticRegression, KNN, RandomForest et HistGradientBoosting, réglés avec le même protocole (`RandomizedSearchCV`, 5 plis, même nombre d'essais). Le critère de sélection est le rappel au budget d'appels.
5. **Suivi des expériences** avec MLflow.
6. **Incertitude:** intervalle de confiance par bootstrap sur le jeu de test.

## Application

L'application Streamlit (`src/bank_compaign/table_app.py`) propose deux modes:
- **Fichier Excel:** télécharge un modèle avec listes de validation, charge le fichier rempli, puis renvoie les clients classés par probabilité.
- **Client unique:** formulaire de saisie et probabilité de souscription.

## Lancer le projet

```bash
uv sync
uv run streamlit run src/bank_compaign/table_app.py
uv run mlflow ui --port 5000
```

Pour réentraîner le modèle, exécuter `src/notebooks/modeling.ipynb` de haut en bas: la dernière étape réécrit `src/bank_compaign/model.joblib`.

## Structure

```
src/
  bank_compaign/
    transformers.py   # EducationImputer et prepare()
    table_app.py      # application Streamlit
    model.joblib      # modèle et liste de colonnes
  data/               # données brutes et modèles Excel
  notebooks/          # exploration et modélisation
```

## Limites

- Les résultats viennent d'un seul découpage train/test. L'intervalle bootstrap mesure la variabilité du jeu de test, pas celle de l'entraînement.
- Le jeu de test a servi à comparer les modèles. Les performances sont donc légèrement optimistes.
- Les probabilités affichées par l'application ne sont pas vérifiées en calibration. Le classement est plus fiable que le pourcentage.
- Aucune analyse de coût n'est incluse (coût d'un appel, gain par dépôt).
- Le jeu de données est équilibré, ce qui n'est pas représentatif d'une vraie campagne.

## Pistes

- Comparer les modèles avec des intervalles de confiance et une validation séparée du test.
- Vérifier la calibration des probabilités.
- Ajouter un indicateur « jamais contacté » à côté de `pdays`.
- Ajouter des tests automatiques sur `prepare()` et l'application.

## Auteur

Ismail Hbilou – IMT Atlantique
