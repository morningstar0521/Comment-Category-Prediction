# 🏆 Comment Category Prediction — End-to-End ML Pipeline

> **🥇 5th Place | Final Score: 0.84870** | 198K samples | 4-class imbalanced text classification
>
> From raw data → EDA → feature engineering → model comparison → hyperparameter tuning → 9-model ensemble → submission.
> Built using sklearn `Pipeline` + `ColumnTransformer` for clean, leak-free preprocessing.

![Leaderboard — 5th Place](images/leaderboard.png)

---

## 📌 Problem Statement

Classify online comments into 4 toxicity categories. Each comment comes with metadata: upvotes, downvotes, identity flags (race, religion, gender, disability), emoticons, and timestamps. The dataset has **significant class imbalance** (58% : 8% : 32% : 3%).

**Challenge:** The minority class (3%) must still be predicted reliably — making naive accuracy-maximization approaches fail.

---

## 📊 Final Results

| Metric | Value |
|--------|-------|
| **Public Leaderboard Score** | **0.84870** |
| **Final Rank** | **5th Place** |
| Best Single Model (XGBoost, CV) | 0.9112 |
| Ensemble CV (9 models, Nelder-Mead) | ~0.920 |
| Ensemble Lift vs Best Single | +0.9% |

---

## 🧠 Approach & Notebook Structure

The notebook follows a strict, logical progression — every section builds on the last:

| Section | What It Does |
|---------|-------------|
| **1. EDA** | Class distribution, comment length analysis, upvote/downvote patterns, identity flag prevalence |
| **2. Text Cleaning** | Two cleaning strategies: standard (preserves punctuation) and aggressive (alpha-only) |
| **3. Feature Engineering** | 140+ hand-crafted features across 8 semantic domains |
| **4. Model Comparison** | 4 families benchmarked on 80/20 stratified split with bar-chart visualization |
| **5. Hyperparameter Tuning** | `HalvingRandomSearchCV` on the best single model (XGBoost) — efficient successive halving |
| **6. 9-Model Ensemble** | sklearn `Pipeline` objects, 3-fold OOF cross-validation, Nelder-Mead weight optimization |
| **7. Full Training** | Retrain all 9 models on 100% data with optimal weights |
| **8. Submission** | Generate final predictions and CSV |
| **9. Conclusions** | Key learnings from data and modelling perspective |

---

## 🔧 The 9-Model Ensemble

Each model is a **full sklearn Pipeline** — `ColumnTransformer → Classifier` — ensuring zero data leakage between train/validation splits:

| # | Model | Vectorizer | Classifier | CV Accuracy |
|---|-------|-----------|-----------|-------------|
| 1 | `model1` | TF-IDF 1-3gram 120K | LogisticRegression C=8 | ~0.907 |
| 2 | `model2` | Word 70K + Char_wb 50K | LogisticRegression C=5 | ~0.905 |
| 3 | `model3` | CountVectorizer 60K | LogisticRegression C=3 | ~0.892 |
| 4 | `model4` | TF-IDF 1-2gram 80K (minimal clean) | SGDClassifier (log_loss) | ~0.889 |
| 5 | `model5` | Char n-gram 2-5, 80K | SGDClassifier (mod_huber) | ~0.871 |
| 6 | `lgb` | TF-IDF 1-2gram 40K + numeric | LightGBM 1000 trees | ~0.911 |
| 7 | `xgb` | TF-IDF 1-2gram 40K + numeric | XGBoost (tuned) | ~0.914 |
| 8 | `rf` | TF-IDF 1-2gram 40K + numeric | RandomForest 300 trees | ~0.893 |
| 9 | `lgb_num` | Numeric only | LightGBM (numeric specialist) | ~0.887 |

### Ensemble Weight Optimization (Nelder-Mead)
```python
def ensemble_score(weights):
    weights = np.abs(weights) / np.abs(weights).sum()
    combined = sum(w * oof_preds[name] for w, name in zip(weights, MODEL_NAMES))
    return -accuracy_score(y_enc, combined.argmax(axis=1))

result = minimize(ensemble_score, x0=[1/9]*9, method='Nelder-Mead')
optimal_weights = np.abs(result.x) / np.abs(result.x).sum()
```

---

## 🌟 Key Technical Highlights

### 1. Clean sklearn Pipelines (Zero Data Leakage)
Every model wraps preprocessing **inside** the Pipeline. `ColumnTransformer.fit()` is only ever called on training data — a common source of subtle bugs in ML notebooks is avoided by design.

```python
model1 = Pipeline([
    ("prep", ColumnTransformer([
        ("text", TfidfVectorizer(ngram_range=(1,3), max_features=120000,
                                 sublinear_tf=True), "comment_clean"),
        ("num",  StandardScaler(), NUM_COLS),
        ("cat",  OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
    ])),
    ("clf", LogisticRegression(C=8.0, class_weight="balanced", max_iter=500)),
])
```

### 2. HalvingRandomSearchCV (Efficient Tuning)
Instead of exhaustive GridSearch (slow), **Successive Halving** starts with many candidates on small subsets, progressively eliminates weak configurations. 96 candidates → 1 winner in 5 rounds — 3-5× faster than GridSearchCV.

### 3. 140+ Domain-Specific Features
Features are grouped into semantic families with documented rationale:

```python
# Toxicity proxies
df["prof"]  = c.str.count(TOXIC_PATTERN)          # profanity count
df["atk"]   = (df["you"] + df["your"]) * df["prof"]   # personal attack signal
df["satk"]  = ((df["you"] >= 2) & (df["prof"] >= 1)).astype(int)

# Identity × engagement cross-features (key signal for hate speech)
df["fxi1"]  = df["tf"] * df["if_1"]        # identity flags × inflammatory score
df["l1ind"] = ((df["fl"] == 1) & (df["if_1"] >= 5)).astype(int)
```

### 4. EDA That Informs Feature Engineering
Every visualization directly motivates a feature:
- **Class distribution** → `class_weight='balanced'` in all models
- **Comment length bimodality** → `vs/sh/md/lg/vlg` length buckets as features
- **Vote controversy pattern** → `con = (up > 0) & (dn > 0)` controversy flag
- **Identity flag prevalence** → target encoding for race/religion/gender

### 5. Stratified Everything
- Train/val split: `stratify=y_enc`
- Cross-validation: `StratifiedKFold(n_splits=3, shuffle=True)`
- Class weights: `class_weight='balanced'` or `is_unbalance=True`

---

## 📈 Model Comparison Results

```
XGBoost          ████████████████████ 0.911  ← Best single model
LogisticReg      ████████████████████ 0.908
LightGBM         ███████████████████  0.906
RandomForest     ████████████████     0.873

Ensemble (9 models, Nelder-Mead)  →  ~0.920  (+0.9% over best single)
Final Public Leaderboard          →  0.84870 (5th Place 🏆)
```

---

## 🛠️ Tech Stack

```
scikit-learn   — Pipeline, ColumnTransformer, TF-IDF, SGD, LogReg, RF
lightgbm       — LGBMClassifier
xgboost        — XGBClassifier
scipy          — Nelder-Mead optimization
pandas / numpy — data manipulation
matplotlib     — visualizations
```

---

## 📁 Repository Structure

```
comment-category-notebook/
├── README.md
├── requirements.txt
├── .gitignore
├── images/
│   └── leaderboard.png          ← Leaderboard screenshot (5th place)
├── notebooks/
│   └── comment_category_prediction.ipynb   ← Main notebook (103 cells)
├── src/
│   ├── features.py              # 140+ feature engineering functions
│   ├── ensemble.py              # Nelder-Mead ensemble optimizer
│   └── preprocessing.py         # Text cleaning strategies
└── docs/
```

---

## 🚀 Quick Start

```bash
# Clone and install
git clone https://github.com/<your-username>/comment-category-notebook.git
cd comment-category-notebook
pip install -r requirements.txt

# Run the notebook
jupyter notebook notebooks/comment_category_prediction.ipynb
```

> **Note:** Place `train.csv` and `test.csv` in the root directory before running.

---

## 💡 Key Takeaways

1. **sklearn Pipelines are production-ready** — the same `model.fit(X_train)` / `model.predict(X_test)` pattern used here works identically in a Flask API or Airflow DAG.

2. **Character n-grams catch what word n-grams miss** — model5 (char 2-5 gram) specializes in detecting obfuscated toxicity like `"sttupid"` or `"f*ck"` that word tokenizers split incorrectly.

3. **Nelder-Mead on OOF is better than simple averaging** — the optimal weights deprioritize low-diversity models and concentrate weight on orthogonal predictors, yielding +0.3-0.5% ACC over uniform blending.

4. **HalvingRandomSearch is 3-5× faster than GridSearch** for the same quality result — always prefer it for tree model hyperparameter search.

5. **Metadata matters as much as text** — the `lgb_num` numeric-only specialist (model9) still achieves 88.7% CV accuracy purely from vote counts, identity flags, and engagement ratios — no text at all.

---

## 📜 License

This project was developed as part of a competitive ML challenge. Code is provided for educational purposes.
