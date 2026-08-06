"""
WHAT THIS DOES:
Reusable hypothesis-testing functions for feature analysis.
Answers: "does this feature actually differ across groups, or could that 
difference be random noise?"
"""
import numpy as np 
import pandas as pd 
from scipy import stats 


def compare_means(df: pd.DataFrame, numeric_col: str, group_col: str):
    """
    T-test: does a numeric feature differ significantly between 
    two groups (e.g. feature values for class 0 vs class 1)?
    """
    groups = df[group_col].unique()
    if len(groups) != 2:
        raise ValueError("T-test needs exactly 2 groups")

    group_a = df[df[group_col] == groups[0]][numeric_col].dropna()
    group_b = df[df[group_col] == groups[1]][numeric_col].dropna()

    # Welch's t-test - doesn't assume equal variance between groups, 
    # which is the safer default (equal-variance t-test breaks silently
    # when that assumption is wrong.)

    t_stat, p_value = stats.ttest_ind(group_a, group_b, equal_var=False)

    print(f"\n{numeric_col} by {group_col}:")
    print(f" Group {groups[0]} mean: {group_a.mean():.3f}")
    print(f" Group {groups[1]} mean: {group_b.mean():.3f}")
    print(f" t-statistic: {t_stat:.3f}, p-value: {p_value:.4f}")
    print(f" {'SIGNIFICANT' if p_value < 0.05 else 'not significant'} at alpha=0.05")

    return t_stat, p_value 

def chi_square_test(df: pd.DataFrame, cat_col: str, target_col: str):
    """
    Chi-square: is a categorical feature associated with the target,
    or are they independent?
    """
    contingency_table = pd.crosstab(df[cat_col], df[target_col])
    chi2, p_value, dof, expected = stats.chi2_contingency (contingency_table)

    print(f"\n{cat_col} vs {target_col}:")
    print(f" chi2: {chi2:.3f}, p_value: {p_value:.4f}, dof: {dof}")
    print(f" {'ASSOCIATED' if p_value < 0.05 else 'independent'} at alpha=0.05")

    return chi2, p_value 

def confidence_interval(data: pd.Series, confidence: float = 0.95):
    """
    Confidence interval for a mean, using the t-distribution
    (correct choice for small/unknown-variance samples - sklearn
    datasets are small enough that this matters).
    """
    n = len(data)
    mean = data.mean()
    sem = stats.sem(data)  #standard error of the mean 
    interval = stats.t.interval(confidence, df=n-1, loc=mean, scale=sem)

    print(f"\n{data.name}: mean = {mean:.3f}, "
          f"{int(confidence*100)}% CI = [{interval[0]:.3f}, {interval[1]:.3f}]")
    return interval 



