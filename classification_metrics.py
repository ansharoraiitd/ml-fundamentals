"""
WHAT THIS DOES:
Full evaluation toolkit - confusion matrix, precision/recall/F1, 
and ROC vs PR curves side by side so the imbalance blind spot is 
visible, not just theoretical.
"""
import numpy as np 
import matplotlib.pyplot as plt 
from sklearn.metrics import (
    confusion_matrix, ConfusionMatrixDisplay, precision_score, 
    recall_score, f1_score, roc_curve, roc_auc_score, 
    precision_recall_curve, average_precision_score 
)


def full_report(y_true, y_pred, y_proba=None, labels=("Negative", "Positive")):
    """One call, everything you need to discuss a classifier's performance."""
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    print("Confusion Matrix")
    print(f"TN={tn}  FP={fp}")
    print(f"FN={fn}  TP={tp}")

    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print(f"\nPrecision: {precision:.3f}  (of predicted positives, how many were right)")
    print(f"Recall:    {recall:.3f}  (of actual positives, how many were caught)")
    print(f"F1:        {f1:.3f}  (harmonic mean — penalizes imbalance between the two)")

    if y_proba is not None:
        roc_auc = roc_auc_score(y_true, y_proba)
        pr_auc = average_precision_score(y_true, y_proba)
        print(f"ROC-AUC:   {roc_auc:.3f}")
        print(f"PR-AUC:    {pr_auc:.3f}")

    return {"precision": precision, "recall": recall, "f1": f1}


def plot_roc_and_pr(y_true, y_proba, title=""):
    """
    Plot ROC and PR curves side by side. On imbalanced data
    these two will visibly disagree — that disagreement IS
    the lesson, not a bug.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    roc_auc = roc_auc_score(y_true, y_proba)
    axes[0].plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.3, label="random guess")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].set_title(f"ROC Curve {title}")
    axes[0].legend()

    prec, rec, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = average_precision_score(y_true, y_proba)
    baseline = y_true.mean()  # a random classifier's PR-AUC equals the positive rate
    axes[1].plot(rec, prec, label=f"AUC = {pr_auc:.3f}")
    axes[1].axhline(baseline, color="k", linestyle="--", alpha=0.3, label=f"random guess ({baseline:.3f})")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].set_title(f"PR Curve {title}")
    axes[1].legend()

    plt.tight_layout()
    fname = f"roc_pr_{title.strip().replace(' ', '_') or 'demo'}.png"
    plt.savefig(fname)
    print(f"Saved {fname}")






  
    



