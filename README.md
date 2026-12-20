# ML Fundamentals From Scratch

Classical ML built from first principles — linear/logistic
regression and KNN implemented from scratch in NumPy — then
bias-variance, SVMs, random forests, and boosting, ending in a
model selection framework built from what the week actually showed,
not a memorized flowchart.

## Structure (roughly chronological)

- `day1_eda.py`, `eda_toolkit.py` — exploratory data analysis
- `day2_inferential_stats.py`, `inferential_stats.py`
- `day5_linear_regression.py`, `linear_regression_scratch.py`, `gradient_descent_cost.png`, `residual_plot.png`
- `day6_logistic_regression.py`, `logistic_regression_scratch.py`, `logloss_convergence.png`
- `day3_bias_variance.py`, `bias_variance_demo.png`
- `day4_metrics.py`, `classification_metrics.py`, `model_evaluation.py`, `roc_pr_imbalanced.png`
- `day1_week2_knn_naive_bayes.py`, `knn_naive_bayes.py`, `knn_k_sweep.png`
- `day2_week2_decision_trees.py`, `decision_trees.py`, `tree_depth_sweep.png`, `tree_visualization.png`
- `day3_week2_svm.py`, `svm_boundaries.py`, `svm_C_sweep.png`, `svm_kernel_comparison.png`
- `day4_week2_random_forest.py`, `random_forest.py`, `rf_n_estimators_curve.png`
- `day5_week2_boosting.py`, `boosting.py`, `boosting_staged_error.png`
- `day6_week2_model_selection.py`, `model_selection_framework.py`, `model_benchmark_results.csv`

## Model selection guide (`MODEL_SELECTION_GUIDE.md`)

The repo includes a decision framework built from the week's actual
results, not a memorized list — e.g.: need to explain individual
predictions to a non-technical stakeholder → shallow decision tree
or logistic regression, trading some accuracy for a model whose
reasoning fits on a whiteboard. Heavy categorical features with
limited tuning time → CatBoost, for its out-of-the-box categorical
handling. The full guide covers interpretability, dataset size,
tuning budget, and categorical-feature tradeoffs across every
algorithm in the repo.

Two cross-cutting lessons worth repeating: distance/margin-based
methods (KNN, SVM) need feature scaling and tree-based methods
don't, and every algorithm here has an identifiable bias-variance
knob (K, max_depth, C, number of estimators).

## Why synthetic data for weeks 1–3

From the decision log: sklearn's built-in datasets were used
deliberately early on, to remove download/cleaning friction and
keep focus on understanding each algorithm itself before dealing
with messy real-world data — real data arrives once the fundamentals
are solid.

## Running it

```bash
git clone https://github.com/ansharoraiitd/ml-fundamentals
pip install -r requirements.txt
python day6_week2_model_selection.py   # reproduces model_benchmark_results.csv
```

## Tech stack

Python · NumPy · scikit-learn · CatBoost · Matplotlib
