"""
WHAT THIS DOES:
RE-USABLE EDA FUNCTIONS - the questions we ask of any new dataset, before touching a model.
"""
import pandas as pd 
import numpy as np 


def quick_look(df: pd.DataFrame):
    """First things to check on my dataset."""
    print("=" * 50)
    print(f"Shape: {df.shape}")
    print("="*50)
    print("\nDtypes:\n", df.dtypes)
    missing = df.isnull().sum()
    print("\nMissing values:\n", missing[missing > 0])
    print("\nDescribe:\n", df.describe())

def outlier_report(df: pd.DataFrame, col: str, method: str = "iqr"):
    """Flag outliers using IQR or z-score method."""
    if method == "iqr":
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1 
        lower, upper = q1 - 1.5*iqr, q3 + 1.5*iqr 
        outliers = df[(df[col] < lower) | (df[col] > upper)]
    #otherwise z-score:    
    else:  
        z = (df[col] - df[col].mean()) / df[col].std()
        outliers = df[z.abs() > 3]
    percentage = len(outliers) / len(df) * 100 
    print(f"{col}: {len(outliers)} outliers ({percentage:.1f}%)")
    return outliers 

def correlation_report(df: pd.DataFrame, target: str, top_n: int = 10):
    """Which features correlate most with the target?"""
    corr = df.corr(numeric_only=True)[target].sort_values(ascending=False)
    print(corr.head(top_n))
    return corr 
    






