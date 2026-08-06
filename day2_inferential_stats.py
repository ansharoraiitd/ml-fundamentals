import pandas as pd
from sklearn.datasets import load_breast_cancer 
from inferential_stats import compare_means, chi_square_test, confidence_interval 

data = load_breast_cancer(as_frame=True)
df = data.frame 
# target: 0 = malignant, 1 = benign 

#Does this mean radius actually differ between malignant and benign? 
compare_means(df, numeric_col="mean radius", group_col="target")

#Confidence interval for mean radius, benign tumors only 
benign = df[df["target"] == 1]["mean radius"]
confidence_interval(benign) 

#For chi-square we need a categorical feature - bin a continuous one into
# "high/low" to demonstrate the test 
df["texture_level"] = pd.cut(df["mean texture"], bins=2, labels=["low", "high"])
chi_square_test(df, cat_col="texture_level", target_col="target")

