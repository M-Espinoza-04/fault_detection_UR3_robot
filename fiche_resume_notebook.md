# Fiche : démarche du notebook *Step 2 + Lab 6*

> Fiche personnelle (en français), **à ne pas mettre dans le rendu**. Elle suit le notebook
> `step2_lab6_notebook_…ipynb` section par section. Pour chaque bloc de code, elle dit **comment il fonctionne**
> (▸) et **ce qu'il donne** (→). Les chiffres sont des ordres de grandeur, pour se repérer.

## Le problème

À chaque seconde, on veut prédire si une **perte de grip va commencer dans les N = 3 prochaines secondes**. On dispose des capteurs du UR3 : courants, températures, vitesses des articulations et courant de la pince.

C'est une classification binaire sur **une seule série temporelle**, enregistrée sur une seule journée, avec très peu d'événements et des classes très déséquilibrées.

Le notebook est construit autour de deux règles :
1. toute statistique qui oriente une décision est calculée **sur la période d'entraînement seulement** ;
2. le **test est utilisé une seule fois**, à la toute fin.

Il y a aussi une règle de construction : seule l'**étiquette** a le droit de regarder dans le futur d'une ligne. Les features n'utilisent que les lignes ≤ t.

```
fichier brut ─► nettoyage ─► cible "avant la perte" ─► features causales ─► split chronologique
                                                                               │
          ┌────────────────────────────────────────────────────────────────────┘
          ▼
 CV dans le train ─► baselines (B0, B1, B2) ─► protocoles publiés ─► AutoML (+ ensembles Lab 6) ─► test (une fois)
                                                                               │
                                                                               ▼
                                                                    diagnostics, risques, plan
```

### Vocabulaire utile

| Terme | Sens |
|---|---|
| **ligne / seconde** | le fichier a ≈ 1 ligne par seconde, donc « décalage de 1 ligne » ≈ « 1 s plus tôt » |
| **événement** | une perte de grip complète (plusieurs lignes consécutives à `grip_lost = 1`) ; son **onset** est sa première seconde |
| **segment** | morceau d'enregistrement continu ; une coupure de plus de 5 s commence un nouveau segment |
| **cycle** | une répétition de la tâche du robot ; `pos` = secondes depuis le début du cycle |
| **ligne prédictible** | ligne sur laquelle on a le droit de faire une prédiction (et donc de s'entraîner et d'évaluer) |
| **PR-AUC** | aire sous la courbe précision-rappel. Un modèle au hasard obtient la **prévalence** (≈ 0,03), pas 0,5 |
| **ROC-AUC** | probabilité qu'une ligne positive ait un score plus élevé qu'une ligne négative. Le hasard vaut 0,5 |
| **rappel d'événements** | part des pertes précédées d'au moins une alerte dans les 3 s avant elles |
| **FA/h** | fausses alarmes par heure. Une fausse alarme est une série d'alertes consécutives sur des lignes négatives |

---

## 0. Setup

**0.1 Imports.** ▸ On charge NumPy, Pandas, SciPy, scikit-learn, Matplotlib, joblib et imbalanced-learn. imbalanced-learn ne sert qu'au Step 4, pour SMOTE. Le Lab 6 ajoute `GridSearchCV`, `BaggingClassifier`, `VotingClassifier`, `ConfusionMatrixDisplay` et `pickle` (pour mesurer la taille des modèles).

**0.2 Configuration, classe `C`.** ▸ Toutes les constantes sont au même endroit :
- `_find_csv()` cherche `UR3CobotOps.csv` dans le dossier du notebook, puis dans ses dossiers parents ;
- `OUT` est le dossier de sortie (`outputs_notebook_lab6/`), avec `figures/`, `tables/` et `models/` ;
- `SEED = 42` assure la reproductibilité ;
- `FAST = True` donne une recherche AutoML 3 fois plus petite ;
- les listes de colonnes : `CUR` (6 courants), `TEM` (6 températures), `SPD` (6 vitesses), `TOOL` (courant de la pince), et `SENSORS`, qui regroupe ces 19 capteurs ;
- les constantes d'expérience : `HORIZON = 3`, `WINDOW = 5`, `GAP = 8`, `MERGE_GAP = 2`, `FFILL_LIMIT = 2`, `SPLIT = 70/15/15`, `N_SPLITS_CV = 5`, `N_BOOT = 1000` (tirages du bootstrap) et `MAX_FA_PER_HOUR = 30`.

→ Le notebook affiche le chemin du CSV et le dossier de sortie. Changer `HORIZON` ici suffit à changer N dans tout le notebook.

**0.3 Style des graphiques, classe `P`.** ▸ Une palette fixe : bleu pour le train ou le modèle principal, orange pour la validation, turquoise pour le test et rouge pour les pertes. `P.save()` enregistre chaque figure dans `figures/` puis l'affiche.

---

## Step 1 : comprendre les données et proposer le pré-traitement

### 1.0 Construire la table d'analyse

Chaque fonction est définie, puis appliquée juste en dessous.

**Chargement et nettoyage : `load_raw()`, `clean()` et `debounce()`.**

▸ `load_raw()` lit le CSV au format français : `;` comme séparateur, `,` comme décimale, et un BOM (d'où `utf-8-sig`).

▸ `clean()` :
- supprime les 11 colonnes vides `Unnamed`, enlève l'espace dans `'cycle '` et renomme `Temperature_T0` en `Temperature_J0` ;
- convertit les timestamps (en enlevant les guillemets parasites) et transforme les `VRAI/FAUX` en 1/0 (`GL_raw`, `PS`) ;
- crée **`sensor_missing`** : vrai si la ligne n'a aucun capteur. Le `Current_J0 = 1.0` de 8 de ces lignes est un faux placeholder, remis à NaN ;
- construit la structure temporelle à partir du temps entre deux lignes (`dt`) :
  - un nouveau **segment** commence si `dt > 5 s` ;
  - la **session** passe de matin à après-midi si `dt > 1 h` ;
  - un nouveau **`cycle_id`** commence chaque fois que le compteur de cycle change de valeur. On ne prend pas directement la valeur du compteur, car elle redescend une fois (233 → 224) et n'est donc pas unique ;
  - `pos` = numéro de la ligne dans son cycle (`cumcount`) ;
- appelle `debounce()` pour obtenir l'étiquette propre `GL`, puis marque l'`onset` (première ligne de chaque perte) et numérote les événements (`event_id`).

▸ `debounce()` parcourt l'étiquette. Quand elle trouve une suite de 1 ou 2 zéros **coincée entre deux 1** du même segment, elle la remplit de 1 : c'est du clignotement d'étiquette, pas une nouvelle perte.

→ 7 409 lignes, dont 54 vides, gardées dans la chronologie. 4 segments, 2 sessions, 249 cycles. 77 épisodes bruts deviennent **72 événements**.

**La cible d'alerte précoce : `make_target()`.**

▸ Pour chaque ligne t, on regarde les lignes t+1 à t+3. Si une perte y apparaît (dans le même segment), alors `y = 1`, et on mémorise :
- `target_event` : quel événement cette ligne annonce ;
- `target_onset_ts` : l'heure de son onset.

▸ Une ligne est **prédictible** si :
- aucune perte n'est en cours à t ;
- les capteurs existent à t ;
- ce n'est pas un doublon ;
- les 5 s passées et les 3 s futures sont dans le même segment.

→ 7 082 lignes prédictibles, dont 209 positives (≈ 3 %). Elles annoncent 71 événements, car le tout premier n'a pas 3 s d'historique avant lui.

**Features causales : `build_base_features()` et `_burst_features()`.**

▸ `build_base_features()` :
- **forward fill causal** des capteurs : on recopie la dernière valeur connue sur 2 s maximum, sans traverser une coupure ;
- `temp_mean` (moyenne des 6 températures), `abs_speed` (somme des |vitesses|) et `pos` ;
- pour les signaux `DYN` (6 courants, courant pince et `abs_speed`) :
  - `lag1` et `lag2` (valeurs 1 et 2 s plus tôt) ;
  - `diff1` (variation sur 1 s) ;
  - `rmean5` et `rstd5` (moyenne et écart-type sur les 5 dernières secondes, uniquement si les 5 valeurs existent) ;
- `temp_mean_diff60` : la vitesse d'échauffement sur 60 s.

▸ `_burst_features()` parcourt le temps ligne par ligne :
- `secs_since_last_gl` : secondes depuis la dernière perte, plafonnées à 600 ;
- `n_gl_last_120s` : nombre d'onsets dans les 120 dernières secondes.

Le point clé : la ligne i est mise à jour **après** le calcul de sa propre feature, donc la ligne t n'utilise jamais son propre label. Les compteurs repartent à zéro après la pause de midi.

→ 65 features candidates. Les features apprises sur les données (résidus au profil de cycle, splines) ne sont **pas** créées ici, mais dans le pipeline (2.3).

**Split chronologique : `chronological_split()`.**

▸ On prend les lignes prédictibles et on place les coupures à 70 % et 85 % :
- chaque coupure est **avancée jusqu'au début du cycle suivant**, pour ne pas couper un cycle en deux ;
- les 8 lignes juste avant chaque coupure deviennent l'**embargo** ;
- `train_period` désigne toute la chronologie avant la validation.

→ Train ≈ 4 960 lignes, validation ≈ 1 060, test ≈ 1 050, embargo 14, et 327 lignes non prédictibles.

### 1.1 Rapport de qualité

▸ Un tableau `check / finding / action` calculé **à partir du fichier**, et non recopié du document du Step 1 :
- colonnes vides, noms à corriger, labels en texte, timestamps entre guillemets ;
- lignes vides, doublons, pas d'échantillonnage, coupures, compteur de cycle, labels.

→ Il corrige deux affirmations du Step 1 :
- les « 2 doublons » sont en réalité des lignes vides qui partagent un numéro de cycle ;
- le compteur passe de **233** à 224, et non de 232 à 224.

Autres constats : il y a 24 trous d'≈ 2 s (une seconde sautée) et seulement 3 vraies coupures (9 s, 31 s et la pause de midi).

### 1.2 Dictionnaire des variables

▸ Pour chaque colonne : type, unité, rôle et commentaire.

→ Deux colonnes sont mises de côté :
- `Robot_ProtectiveStop` est un autre défaut, sans lien avec les pertes de grip ;
- `cycle` n'est pas une feature, car il encode le temps.

### 1.3 Statistiques descriptives

▸ Pour chaque capteur, on calcule `describe()`, l'asymétrie (skew) et l'aplatissement (kurtosis), ainsi que :
- un test de normalité (`normaltest`) ;
- l'autocorrélation à 1 s, et le **n effectif** n(1−ρ)/(1+ρ) : combien de lignes « vraiment indépendantes » cela représente ;
- la part de valeurs au-delà de 5 écarts-types, et la part de valeurs ≈ 0.

La règle IQR n'est pas utilisée : les vitesses sont nulles la moitié du temps, donc l'IQR vaut ≈ 0 et tout deviendrait « aberrant ».

→ Constats :
- aucun capteur n'est gaussien ;
- les courants ont des queues lourdes ;
- les températures sont quasi constantes d'une seconde à l'autre (autocorrélation ≈ 1) ;
- les valeurs extrêmes sont rares et physiquement plausibles.

→ Conséquences : on n'enlève aucune valeur aberrante, on impute par la médiane et on calcule les intervalles de confiance par bootstrap de cycles.

### 1.4 Déséquilibre des classes

▸ On reconstruit la cible pour N = 1 à 5 avec `make_target(df, horizon=N)` et on compte les positifs. Trois graphiques :
- les classes du label brut ;
- la durée des événements ;
- la prévalence en fonction de N.

→ 3,3 % des lignes sont des lignes de perte. Les événements durent 2 s en médiane. Avec N = 3, il y a ≈ 3 % de positifs (1 pour 33), et la prévalence augmente avec N.

→ Conséquence : on n'utilise pas l'**accuracy**, car « toujours prédire pas de perte » donne déjà 97 %. On utilise la PR-AUC et le rappel d'événements.

### 1.5 Lignes manquantes

▸ Une frise montre où se trouvent les lignes vides, les secondes sautées et les onsets. Deux **tests exacts de Fisher**, qui comparent des proportions dans un tableau 2×2 :
- lignes vides contre session (matin ou après-midi) ;
- lignes vides contre « dans les 10 s avant un onset ».

→ Les lignes vides sont plus fréquentes l'après-midi (p ≈ 0,002) mais **pas liées aux pertes** (p ≈ 0,36).

→ Conséquence : on les garde comme « secondes sans mesure », on ne prédit jamais dessus, et le forward fill de 2 s maximum maintient les fenêtres voisines.

### 1.6 Corrélation, multicolinéarité et réduction (période d'entraînement)

▸ Bloc 1 : une heatmap de **Spearman** (corrélation des rangs, robuste aux queues lourdes) entre les 19 capteurs.

▸ Bloc 2 :
- `vif()` calcule le **VIF** (Variance Inflation Factor) en régressant chaque variable sur toutes les autres : VIF = 1/(1−R²). Au-delà de 10, la variable est très redondante ;
- on le calcule avant et après remplacement des 6 températures par leur moyenne ;
- une PCA sur les températures, et une sur les 19 capteurs.

→ Les 6 températures sont presque identiques : VIF jusqu'à ≈ 9 000, et la 1ʳᵉ composante explique 99,9 % de leur variance. Elles sont donc remplacées par **moyenne + vitesse d'échauffement**.

→ Il reste des couplages entre vitesses, mais chaque articulation apporte sa propre information.

→ Pas de PCA globale : elle garde la variance, pas l'information utile pour prédire, et les features perdent leur sens physique.

### 1.7 Non-stationnarité et confusion

▸ Pour chaque bloc de 500 lignes, on calcule le taux de perte et la température moyenne, puis on trace les deux graphiques l'un au-dessus de l'autre.

→ Les pertes sont ≈ 4× plus fréquentes au début de la journée, quand le robot est froid. Ensuite le robot reste chaud, y compris en validation et en test.

→ La température et « le début de journée » sont donc **confondus**. Un modèle qui utilise la température apprendrait surtout « c'est le matin », ce qui n'arrive jamais en test. Ce point est vérifié par ablation au Step 5.

### 1.8 Quels signaux annoncent la perte ?

▸ **`bootstrap_ci()`** (outil réutilisé partout ensuite) :
1. tire des **cycles entiers** au hasard, avec remise ;
2. recalcule le score sur les lignes de ces cycles ;
3. répète 1 000 fois ;
4. prend les percentiles 2,5 % et 97,5 %.

Avec `score_b`, il calcule la **différence** entre deux modèles sur les mêmes tirages : c'est la comparaison appariée.

▸ Pour chaque feature, on calcule deux ROC-AUC :
- avec le label « **pendant** » la perte ;
- avec notre cible « **avant** ».

On calcule aussi l'information mutuelle, et l'intervalle de confiance par bootstrap pour les 10 meilleures features.

On utilise la ROC-AUC et non la PR-AUC parce qu'elle a une référence fixe (0,5) et qu'elle est symétrique. Une AUC de 0,3 est aussi informative qu'une AUC de 0,7 : le signal varie simplement dans l'autre sens.

→ Les features qui gardent de l'information **avant** la perte :
- `Current_J1_rmean5`, le courant moyen de l'épaule sur 5 s (≈ 0,72) ;
- ses lags ;
- `Current_J1_rstd5`, plus faible avant une perte ;
- `secs_since_last_gl` (≈ 0,31) : une perte récente augmente le risque, les pertes arrivent en **rafales**.

→ D'autres features ne sont informatives que *pendant* la perte, comme `Current_J2`. Elles montrent les conséquences de la perte, pas ses causes.

→ La température et le courant de la pince seuls sont faibles. Aucune feature ne suffit seule : il faut combiner plusieurs signaux avec des fenêtres passées.

### 1.9 Écarts entre épisodes

▸ On trace l'histogramme du nombre de lignes normales entre deux épisodes bruts.

→ 5 écarts ne font que 1 ou 2 lignes, tous les autres sont nettement plus longs. Cela justifie `MERGE_GAP = 2`. Sans cette fusion, chaque « trou » créerait un faux nouvel événement très facile à prédire, puisque une perte vient d'avoir lieu.

### 1.10 Proposition de pré-traitement

▸ Un tableau « étape / justification / ajusté sur / s'applique à ». Ce qui est **appris** à partir des données est ajusté dans le pipeline, sur le fold d'entraînement :
- profil de cycle, splines ;
- imputation, normalisation ;
- poids de classe.

Le reste est déterministe et peut s'appliquer à toute la chronologie sans fuite.

---

## Step 2 : plan d'apprentissage et de test

**Préparation unique : `Prepared` et `prepare()`.** ▸ `prepare()` enchaîne `load_raw → clean → make_target → build_base_features → chronological_split` et renvoie `D`, qui contient `df`, `X` et `part`. `D.get("train")` renvoie les features, les labels et les lignes complètes d'un ensemble.

→ `D` est construit une seule fois et réutilisé partout. `prepare(horizon=N)` sert aussi à refaire tout le pipeline pour un autre N (5.5).

### 2.1 Ensembles train / validation / test

▸ `split_summary()` décrit chaque ensemble : nombre de lignes, de positifs, d'événements et de cycles, heures de début et de fin, température moyenne. Une frise colore les ensembles et marque les onsets.

→ Train : 50 événements. Validation : 12. **Test : 9.** Validation et test sont à la fin de l'après-midi, robot chaud (≈ 37 °C contre 34 °C en train).

→ Avec 9 événements, rater un seul événement fait perdre 11 points de rappel. D'où les intervalles de confiance partout.

### 2.2 Validation croisée dans le train

▸ `ts_cv()` est le `TimeSeriesSplit` standard : 5 folds de même nombre de **lignes**, en fenêtre croissante, avec un écart de 8 lignes.

▸ `event_balanced_cv()` place les frontières des folds aux quantiles des **événements**, pour que chaque fold de validation contienne le même nombre de pertes. Chaque fold s'entraîne sur tout ce qui précède, moins 8 lignes. La fonction renvoie une liste `(indices_train, indices_val)` qu'on peut passer en `cv=` à scikit-learn.

▸ `fold_table()` compare les deux découpages.

→ Avec `TimeSeriesSplit`, le fold 3 couvre la pause de midi et ne contient **qu'un seul événement** : sa PR-AUC n'a pas de sens. Les folds équilibrés en contiennent 8 à 9 chacun, et ce sont eux qui servent à tous les réglages.

### 2.3 Pipeline et courbes d'apprentissage

▸ `feature_blocks()` range les colonnes par blocs : `raw`, `temp_all`, `temp_mean`, `window`, `burst`.

▸ **`FeatureMaker`**, un transformeur scikit-learn maison :
- ses paramètres activent ou désactivent des blocs : `window`, `residual`, `burst`, `temperature` (`mean`, `all` ou `none`) et `pos_encoding` (`raw`, `spline` ou `none`) ;
- `fit()` apprend, **sur les lignes d'entraînement seulement** :
  - le **profil normal du cycle** : la médiane de chaque signal pour chaque valeur de `pos`. Les positions rares, vues moins de 20 fois, sont regroupées ;
  - les **splines** de `pos`, des bosses lisses qui permettent à un modèle linéaire d'avoir un risque non monotone le long du cycle ;
- `transform()` produit :
  - les colonnes choisies ;
  - les **résidus**, soit la valeur moins le profil normal à la même position (« est-ce anormal pour ce moment du cycle ? ») ;
  - la position, brute ou en splines.

▸ `make_pipeline()` assemble `FeatureMaker → SimpleImputer(median) → scaler → SelectKBest (optionnel) → modèle`. Comme tout est dans le pipeline, la validation croisée réajuste tout sur chaque fold d'entraînement : c'est ce qui évite les fuites.

▸ `scores()` renvoie `predict_proba` si le modèle l'a, et sinon `decision_function`.

→ La démonstration montre combien de features le pipeline produit : 71 par défaut, 73 avec les rafales, 26 sans fenêtres ni résidus.

**Courbes d'apprentissage.** ▸ `cross_validate(..., return_train_score=True)` sur les folds équilibrés, pour trois modèles :
- une régression logistique ;
- une forêt sans contrainte ;
- une forêt à grandes feuilles.

On compare le score sur le fold d'entraînement à celui sur le fold futur.

→ La logistique a un score train ≈ 0,35 et un score CV ≈ 0,21 : les deux sont bas et proches, c'est du **sous-apprentissage**.

→ La forêt libre a un score train de 1,0 et un score CV ≈ 0,36 : c'est du **sur-apprentissage**.

→ Les grandes feuilles réduisent l'écart, mais aussi le score.

→ Le score CV monte dans les derniers folds : plus d'historique aide, ce qui plaide pour réentraîner sur train + validation avant un déploiement.

→ Lab 6 (sans changement) : c'est exactement l'exercice biais/variance sur `max_depth` et `min_samples_leaf`.

### 2.4 et 2.5 Expériences de fuite

▸ **A.** La même forêt, évaluée avec un K-fold **mélangé** puis avec notre CV temporelle.

▸ **B.** La même forêt, avec des fenêtres glissantes **centrées** (`center=True`, qui utilisent t+1 et t+2), puis avec des fenêtres causales.

→ Le mélange gonfle la PR-AUC de **+22 %** et masque la variation entre périodes. Les fenêtres centrées la gonflent de **+32 %**. Ces deux « progrès » disparaîtraient en production.

→ C'est la preuve chiffrée que le protocole est nécessaire. La cellule de lecture récapitule aussi la checklist anti-fuite et les méthodes d'évaluation.

---

## Step 3 : baselines et calibration

▸ Bloc de préparation : on récupère `Xtr/ytr`, `Xva/yva` et `Xte/yte` depuis `D`, et on recrée les folds `cv`.

**3.0 [Lab 6, aucun changement] Les pièges de l'exercice 1.** ▸ Un tableau qui vérifie, piège par piège, que le projet les évite déjà :
- `cv=2` ;
- les folds mélangés ;
- une recherche ajustée sur tout le jeu de données ;
- `best_score_` lu comme un score de test ;
- l'accuracy sur des classes déséquilibrées ;
- un scaler hors du pipeline ;
- un test utilisé plusieurs fois.

### 3.1 B0 et B1

▸ `PriorBaseline` (**B0**) donne à toutes les lignes le même score : la prévalence du train. C'est le « zéro » de l'échelle PR-AUC.

▸ `CyclePositionBaseline` (**B1**) calcule, pour chaque position `pos`, le taux de positifs observé dans le train. Ce taux est **lissé vers la moyenne** : on ajoute `alpha` « lignes fictives » au taux moyen, pour que les positions rares ne donnent pas des taux extrêmes. Au-delà de `cap` secondes, toutes les positions partagent le même taux. B1 n'utilise **aucun capteur**.

▸ L'ordre `ClassifierMixin, BaseEstimator` des classes parentes est une correction du Lab 6. Sans lui, scikit-learn ne reconnaît pas ces classes comme des classifieurs, et `GridSearchCV` échoue.

▸ Lab 6 : `alpha` et `cap` ne sont plus fixés à la main, ils sont choisis par `GridSearchCV` (6 × 4 = 24 configurations, mêmes folds, PR-AUC).

→ La surface est **plate** (0,070 à 0,073) : ces paramètres ne comptent pas. La recherche choisit alpha = 100 et cap = 40. Le profil de B1 montre un risque plus élevé à certains moments du cycle (début et milieu).

### 3.2 Choix de C et des poids de classe pour B2

▸ `lr_pipe()` construit **B2** : une régression logistique sur les capteurs de la seconde courante, la température moyenne et les splines de `pos`. Pas de fenêtres, pas de résidus, pas de rafales.

▸ Lab 6 : `GridSearchCV` sur **C × class_weight** (13 × 2 = 26 configurations).
- `C` est l'inverse de la pénalité L2. Un C petit donne un modèle simple (risque de sous-apprentissage), un C grand un modèle souple (risque de sur-apprentissage).
- On garde le `class_weight` de `best_params_`.
- Pour C, on applique la **règle 1-SE appariée** :
  1. pour chaque C, on calcule fold par fold la différence avec le meilleur C ;
  2. on prend la moyenne de ces différences et leur écart-type de la moyenne ;
  3. on garde le **plus petit C** qui n'est pas significativement moins bon que le meilleur.
- Comme on compare sur les mêmes folds, l'énorme variation d'un fold à l'autre s'annule.

▸ Le code calcule aussi la règle 1-SE classique, pour montrer qu'elle choisirait un C beaucoup trop petit.

→ La recherche préfère **pas de poids de classe** (≈ 0,143 contre 0,129). Le score monte jusqu'à C ≈ 0,3, puis reste plat. La règle appariée garde **C = 0,316**.

→ Les scores train et CV restent proches et bas : B2 est limité par sa **forme linéaire**, pas par du sur-apprentissage.

→ L'écart entre « avec » et « sans » poids est petit comparé au bruit entre folds : c'est une préférence faible.

### 3.3 Calibration des probabilités (validation)

▸ On compare trois variantes sur la validation :
- B2 (sans poids) ;
- la même avec poids équilibrés ;
- poids équilibrés + **recalibration sigmoïde (Platt)**. Platt ajuste une petite logistique qui corrige les probabilités, apprise sur les folds temporels.

On trace le diagramme de fiabilité (probabilité prédite contre fréquence observée) et la distribution des probabilités. Le **Brier** est l'erreur quadratique des probabilités : plus il est bas, mieux c'est.

→ Les poids équilibrés **gonflent** les probabilités : prédiction moyenne ≈ 28 % pour un taux réel de 3 %. Sans poids, ou après Platt, on retombe à ≈ 2,4 %.

→ La PR-AUC de validation est un peu meilleure avec les poids, ce qui contredit la CV. Avec 12 événements, le classement est bruité. On suit la CV, et la validation sert seulement aux seuils.

→ Bonus : les probabilités de B2 sont utilisables telles quelles par un opérateur.

### 3.4 Seuils, métriques et résultats des baselines

▸ **Outils de métriques :**
- `best_f1_threshold()` : le seuil qui maximise le F1 sur la validation ;
- `row_metrics()` : PR-AUC, ROC-AUC, précision, rappel, F1, balanced accuracy, matrice de confusion et Brier ;
- `event_metrics()` :
  - un événement est **détecté** si au moins une des lignes qui l'annoncent dépasse le seuil ;
  - le **temps d'avance** est l'écart entre l'onset et la première alerte ;
  - les **fausses alarmes** sont des séries d'alertes consécutives sur des lignes négatives, rapportées à l'heure ;
- `bootstrap_event_recall()` : l'intervalle de confiance du rappel d'événements par bootstrap de cycles. Les événements sont renumérotés à chaque tirage pour qu'un cycle tiré deux fois compte deux fois ;
- `fa_constrained_threshold()` : essaie des seuils croissants et garde **le plus bas qui reste ≤ 30 FA/h** sur la validation.

▸ Bloc d'évaluation : pour B0, B1 et B2 :
1. on calcule les scores en validation et en test ;
2. on choisit les deux seuils **sur la validation** ;
3. on mesure tout en validation et en test, avec des intervalles de confiance sur le test.

→ Test : B1 ≈ 0,07 et B2 ≈ 0,08 de PR-AUC, pour une prévalence de 0,025. Les intervalles se chevauchent.

→ Au seuil F1, B2 détecte 6 événements sur 9, mais avec **≈ 350 FA/h**, soit une alarme toutes les 10 s.

→ À ≤ 30 FA/h, B2 détecte 1 événement sur 9 et B1 aucun. Les baselines sont inutilisables en pratique : c'est le niveau à battre.

▸ Coefficients de B2 : on trace les 15 plus grands coefficients standardisés (rouge : ils augmentent le risque ; bleu : ils le diminuent). Les scores et les modèles sont sauvegardés pour le Step 5.

→ Les **splines de position** dominent : B2 est surtout un B1 lissé. Ensuite vient `Current_J1` (le courant de l'épaule augmente le risque). La température diminue le risque, ce qui reflète l'effet « matin froid ».

---

## Step 4 : comparaison avec l'état de l'art

**4.1 Résultats publiés.** ▸ Un tableau de 5 études : la cible, les modèles, le type de split, les scores et nos remarques.

→ Toutes évaluent la **seconde courante** (le défaut est déjà là), souvent avec un split aléatoire. Les scores ≈ 0,99 ressemblent à un test rééquilibré par SMOTE. Les chiffres de Liu (2025) sont encore à revérifier.

**4.2 Rejouer leurs protocoles.** ▸ `models()` crée 3 modèles par défaut (forêt, k-NN, logistique), et `evaluate()` les entraîne et les mesure au seuil 0,5. Cinq protocoles :

| Protocole | Ce qu'il fait |
|---|---|
| **P1** | label « pendant », split aléatoire 70/30 |
| **P2** | SMOTE sur **tout** le jeu de données **avant** le split (le test devient synthétique et équilibré à 50 %) |
| **P3** | SMOTE seulement sur le train (usage correct) |
| **P4** | label « pendant », split **chronologique** |
| **P5** | notre tâche : alerte 3 s avant, chronologique |

**4.3 La même forêt sous les 5 protocoles.** ▸ Un graphique de la ROC-AUC, de la PR-AUC et du F1 pour chaque protocole.

→ P1 et P2 **reproduisent la littérature** (ROC-AUC ≈ 0,93, puis ≈ 0,999 avec SMOTE avant le split).

→ La même forêt tombe à une PR-AUC ≈ 0,29 en chronologique (P4), et ≈ 0,11 sur notre tâche (P5).

→ Les scores publiés mesurent la **reconnaissance** d'un défaut visible, pas son **anticipation**. On ne peut pas comparer directement : nos références restent B0, B1 et B2.

---

## Step 5 : AutoML v0.1

▸ Un AutoML « maison » avec scikit-learn. Les librairies AutoML mélangent les données pour leur validation interne, ce qui casserait la règle temporelle.

▸ Bloc de préparation : on récupère les ensembles et les folds.

### 5.1 Espace de recherche

▸ `FEAT` rend les blocs de features (`window`, `residual`, `burst`, `temperature`) **hyper-paramètres** de chaque famille. `SCALE` (Standard ou Robust) et `SELECT` (garder toutes les features, ou les 20 ou 40 meilleures selon un test F) s'ajoutent pour les modèles sensibles à l'échelle.

▸ `SPACE` associe à chaque famille un pipeline, des distributions de paramètres et un nombre de tirages :
- logistique (L1/L2) ;
- SVM RBF ;
- k-NN ;
- arbre ;
- forêt ;
- extra trees ;
- gradient boosting (HGB).

`loguniform` tire des valeurs sur une échelle logarithmique.

▸ `short()` résume une configuration en texte court.

→ Lab 6 (sans changement) : on garde `RandomizedSearchCV`. Une grille complète pour le boosting ferait ≈ 7 800 configurations, soit environ 25 h de calcul.

### 5.2 Recherche aléatoire par famille

▸ Pour chaque famille, `RandomizedSearchCV` est lancé sur les **folds équilibrés en événements**, avec la PR-AUC comme score et `refit=False`. On garde la meilleure configuration (le champion) et tout le classement (`board`), avec l'écart entre score train et score CV.

→ Le gradient boosting est le meilleur (≈ 0,44), devant la forêt et les extra trees (≈ 0,35). Les autres restent ≤ 0,24.

→ Les écarts-types entre folds sont aussi grands que les écarts entre familles : la CV seule ne peut pas les classer de façon fiable.

### 5.3 Champions comparés sur la validation

▸ Chaque champion est recréé avec `clone()` (pour ne jamais modifier le modèle de référence), réentraîné sur tout le train, puis mesuré sur la validation : PR-AUC, et rappel d'événements à ≤ 30 FA/h. Le meilleur en validation devient le **modèle final**, sauvegardé avec `joblib` et en JSON.

→ Le gradient boosting gagne largement (≈ 0,60 en validation, 8 événements sur 12).

→ La forêt et les extra trees chutent (≈ 0,16) : leurs champions ont été tirés **sans** les features de rafale.

▸ **Leaderboard.** ▸ Chaque point gris est une configuration essayée. En bleu, le champion en CV ; en orange, le même champion en validation.

→ À l'intérieur d'une même famille, le score varie énormément selon les blocs de features : le choix des features compte autant que celui du modèle.

▸ **Carte de sur-apprentissage.** ▸ Score train contre score CV pour chaque configuration. Plus un point est au-dessus de la diagonale, plus il sur-apprend.

→ Tous les modèles flexibles atteignent ≈ 1,0 en train avec environ 50 événements. Seuls les scores futurs comptent, et plus de données serait le vrai levier.

### 5.3b [Lab 6] Ensembles : bagging et soft voting

▸ **(a) Bagging.** On met l'arbre champion dans un `BaggingClassifier`. `n_estimators` (10, 50 ou 100 arbres) et `max_samples` (taille de chaque échantillon bootstrap) sont choisis par `GridSearchCV`. Chaque arbre est entraîné sur un échantillon tiré avec remise **à l'intérieur du fold d'entraînement**, puis on fait la moyenne des arbres.

▸ **(b) Soft voting.** On fait la moyenne des probabilités des champions des **3 meilleures familles en CV** : HGB, forêt et extra trees. Ils sont choisis sur la CV, pour que la comparaison en validation reste honnête.

▸ **(c) Tableau comparatif.** Pour chaque modèle :
- la PR-AUC en CV et en validation ;
- le rappel d'événements à ≤ 30 FA/h ;
- le temps d'inférence (`inference_time()` : moyenne sur 10 passages) ;
- la taille (`pickle`) ;
- l'interprétabilité.

▸ **(d) Graphiques.** Un graphique en barres CV contre validation, et les matrices de confusion en validation.

→ Le **bagging aide beaucoup l'arbre** : en validation ≈ 0,20 → 0,40, et 2 → 5 événements sur 12. Il réduit la variance d'un modèle instable, comme dans le Lab 6.

→ Le **voting n'aide pas** (≈ 0,42, sous le HGB seul à 0,60). Ses deux autres membres, construits sans les rafales, sont faibles et diluent le meilleur.

→ Le voting est aussi le plus lent, le plus lourd et le moins lisible.

→ Le modèle final reste le **HGB**, donc le test n'est toujours utilisé qu'une fois.

▸ Pas de bagging de B2 : un modèle linéaire est stable, et B2 est limité par son biais. Pas de stacking non plus, car il exige des folds K-fold, qui feraient prédire le passé avec le futur.

### 5.4 Évaluation finale sur le test (une seule fois)

▸ Les scores du modèle final et des baselines (rechargés depuis le fichier sauvegardé) sont calculés sur le test, aux deux seuils choisis **sur la validation**, avec les intervalles de confiance.

▸ Δ PR-AUC (AutoML − B2 et AutoML − B1) par **bootstrap apparié** : si l'intervalle ne contient pas 0, la différence est significative.

▸ `event_table()` classe chaque événement en « isolé » ou « de suite » (moins de 60 s après une autre perte) et indique s'il a été détecté.

→ À ≤ 30 FA/h, l'AutoML détecte **4 événements sur 9** (IC 95 % ≈ [0,12 ; 0,83]), avec ≈ 2,8 s d'avance, contre 1 sur 9 pour B2.

→ PR-AUC test ≈ 0,37, soit environ 15 fois la prévalence. La différence est **significative** contre B1 et contre B2.

→ Les intervalles sont très larges (18 min et 9 événements), et le score de test est plus bas que celui de validation, qui était optimiste puisqu'il a servi à choisir.

→ La moitié des pertes isolées est détectée.

▸ **Courbes précision-rappel sur le test.**

→ La courbe de l'AutoML est bien au-dessus de celles des baselines, qui collent à la prévalence.

→ Le modèle alerte sur *certaines* des 3 secondes avant une perte, pas sur toutes : le rappel par ligne sous-estime son utilité, et le rappel d'événements est la vraie mesure.

▸ **Frise du test.** ▸ Le score dans le temps, le seuil, et les onsets réels.

→ On voit les 4 détections et les 5 ratés : le premier événement de la période, deux pertes isolées et deux pertes de suite.

→ La paire de pertes rapprochées en fin de période illustre la rafale : la première est ratée, la seconde est anticipée grâce à « une perte vient d'avoir lieu ».

### 5.5 Diagnostics (train et validation uniquement)

▸ **Ablation.** On reprend la configuration finale et on inverse **un bloc à la fois** : sans fenêtres, sans résidus, sans rafales, avec la température, sans la position. On note le score CV et le score en validation.

→ Sans les **features de rafale**, la validation passe de ≈ 0,60 à **≈ 0,23** : ce sont elles qui portent l'essentiel du signal.

→ Les fenêtres passées comptent aussi. Les résidus et la position apportent peu une fois les fenêtres présentes.

→ Ajouter la température fait baisser la validation : c'est la confusion « matin froid » du Step 1.

▸ **Sensibilité à l'horizon.** Pour N = 1, 2, 3 et 5, on refait **tout** (`prepare(horizon=N)`, nouveaux folds), avec et sans rafales. On mesure le « lift » = PR-AUC / prévalence (1 = hasard).

→ Avec les rafales, le score bouge peu avec N.

→ Sans les rafales, il s'effondre quand N grandit. L'information des **capteurs** est donc concentrée dans la **dernière seconde** avant l'onset. Il y a deux explications possibles :
- un vrai précurseur très court ;
- un label `grip_lost` enregistré un peu **après** la perte physique (risque R2).

→ Il faut un test qui retire la dernière seconde avant chaque onset.

▸ **Importance par permutation.** Sur la validation, on mélange une colonne et on mesure la baisse de PR-AUC.

→ `secs_since_last_gl` domine très largement. Viennent ensuite `Current_J1_rmean5`, `Current_J1_rstd5`, la position dans le cycle et `Current_J3_rmean5`.

→ L'importance se répartit entre features corrélées (lags et fenêtres), donc l'ablation par bloc est la lecture la plus fiable.

---

## Conclusions et suite

- **Résumé des résultats** (cellule « Summary ») :
  - données et protocole ;
  - la fuite compte (+22 %, +32 %, 0,999 contre 0,11) ;
  - les baselines sont inutilisables ;
  - l'AutoML détecte 4 événements sur 9 à ≤ 30 FA/h, une différence significative ;
  - le moteur principal est la rafale ;
  - question ouverte : le timing du label.
- **Lab 6** (tableau des effets) :
  - recherche par grille sur B1 : rien ne change ;
  - recherche par grille sur B2 : pas de poids de classe, C = 0,316 ;
  - le bagging améliore nettement l'arbre ;
  - le voting n'est pas retenu ;
  - stacking et grille complète non faits, justifié ;
  - modèle final et test inchangés.
- **Risques identifiés :**
  - peu d'événements ;
  - timing de l'étiquette `grip_lost` ;
  - disponibilité en temps réel des features de rafale ;
  - une seule journée de données (dérive) ;
  - sur-utilisation de la validation ;
  - recherche d'hyper-paramètres incomplète ;
  - fatigue des alertes ;
  - lignes manquantes en production.
- **Plan pour la suite :**
  - évaluation sur plusieurs fenêtres glissantes (rolling-origin) ;
  - vérifier ce que signifie `grip_lost` et à quel moment il bascule ;
  - recherche Optuna ;
  - XGBoost / LightGBM, et un voting de modèles qui ont tous les rafales (HGB + arbre bagué) ;
  - un modèle hors programme (CNN 1-D / TCN / LSTM) ;
  - toujours rapporter le modèle **sans** features de rafale.

**L'idée à retenir :** tout le notebook vise à mesurer une performance **honnête**. Il faut prédire *avant* la perte, ne jamais laisser le futur entrer dans le train, et chiffrer l'incertitude. C'est pour cela que les scores sont bien plus bas que dans la littérature, et c'est précisément ce qu'on défend.
