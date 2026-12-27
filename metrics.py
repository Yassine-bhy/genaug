import numpy as np
from load import CLASSES

def confusion(preds, labels, C):
    """creates the confusion matrix"""
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    counts = np.bincount(labels * C + preds, minlength=C*C)
    return counts.reshape(C,C)

def per_class(cm):
    """returns presision, recall and f1 of every class, 0 for a class never seen or predicted"""
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    precision = tp/np.maximum(predicted, 1)
    recall = tp / np.maximum(support, 1)
    f1 = 2*tp/np.maximum(support+predicted, 1)
    return precision, recall, f1

def summary(cm, study):
    _, recall, f1 = per_class(cm)
    result = {
        "study_f1":float(f1[study].mean()), 
        "macro_f1":float(f1.mean()),
        "balanced_accuracy": float(recall.mean()),
        "mcc": mcc(cm),
        "study_recall": float(recall[study].mean())
    }
    for c, code in enumerate(CLASSES):
        result[f"f1_{code}"]=float(f1[c])
    for c, code in enumerate(CLASSES):
        result[f"recall_{code}"]=float(recall[c])
    return result

def mcc(cm):
    n = cm.sum()
    correct = np.trace(cm)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    top = correct * n - np.sum(predicted*support)
    bottom = np.sqrt(float(n**2 - np.sum(predicted**2)) * float(n**2 - np.sum(support**2)))
    return float(top / bottom) if bottom > 0 else 0.0

