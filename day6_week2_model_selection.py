# day6_week2_model_selection.py
from sklearn.datasets import load_breast_cancer
from model_selection_framework import benchmark_all_models

data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target

print("=" * 60)
print("FULL WEEK 2 MODEL BENCHMARK")
print("=" * 60)
results_df = benchmark_all_models(X, y)

print("\n" + "=" * 60)
print("RANKED RESULTS")
print("=" * 60)
print(results_df.to_string(index=False))

results_df.to_csv("model_benchmark_results.csv", index=False)
print("\nSaved model_benchmark_results.csv")