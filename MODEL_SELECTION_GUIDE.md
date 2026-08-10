# Model Selection Guide

A decision framework built from Week 2, not a memorized list.

## Start here: what does the problem actually need?

**Need interpretability (regulated domain, must explain individual
predictions to a non-technical stakeholder)?**
→ Decision Tree (shallow) or Logistic Regression. Sacrifice some
accuracy for a model whose reasoning can be drawn on a whiteboard.

**Small dataset, low-dimensional, need a fast reliable baseline?**
→ KNN or Naive Bayes. Minimal tuning, fast to implement, good
sanity-check numbers before reaching for anything heavier.

**Tabular data, moderate size, want the best accuracy without
heavy tuning?**
→ Random Forest first (few knobs, hard to badly misconfigure,
resistant to overfitting via averaging) — then boosting if more
accuracy is worth the extra tuning effort.

**Need the best possible accuracy on tabular data, willing to
tune, dataset is large?**
→ XGBoost or LightGBM. LightGBM specifically if the dataset is
large enough that training speed matters.

**Heavy categorical features, limited time to tune?**
→ CatBoost. Handles raw categoricals without manual encoding,
strong out-of-the-box defaults.

**Non-linear boundary, small-to-medium dataset, some noise
tolerance needed?**
→ SVM with RBF kernel. Not the first choice for large datasets
(training scales poorly), but strong on smaller, cleaner problems.

## Cross-cutting lessons from this week (worth repeating in an interview)

- **Distance/margin-based methods need scaling. Tree-based methods
  don't.** (KNN, SVM vs. everything else this week.)
- **Every algorithm has a bias-variance knob** — K, max_depth, C,
  n_estimators, learning_rate — the tradeoff is structurally the
  same each time, only the knob's name changes.
- **Bagging (Random Forest) reduces variance via independent
  averaging. Boosting reduces bias via sequential correction.**
  They're complementary tools, not strictly ranked.
- **A "wrong" simplifying assumption (Naive Bayes' independence
  assumption) doesn't always break a model** — it only needs to
  preserve the correct *ranking* of classes, not exact probabilities.
  