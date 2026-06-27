"""Forecast verification metrics for AgniDrishti."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd


def compute_metrics(
    predictions: pd.Series,
    labels: pd.Series,
    lead_times: np.ndarray | List[float],
) -> Dict[str, float]:
    """Compute TPR, FAR, TSS, AUC-ROC, median lead time."""
    pred = np.asarray(predictions, dtype=int)
    lab = np.asarray(labels, dtype=int)

    tp = int(((pred == 1) & (lab == 1)).sum())
    fp = int(((pred == 1) & (lab == 0)).sum())
    fn = int(((pred == 0) & (lab == 1)).sum())
    tn = int(((pred == 0) & (lab == 0)).sum())

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    far = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    tss = tpr - far

    # AUC-ROC approximation via trapezoidal rule over prediction confidence proxy
    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(lab, pred)) if len(np.unique(lab)) > 1 else 0.5
    except Exception:
        auc = 0.5

    lead = np.asarray(lead_times, dtype=float)
    median_lead = float(np.median(lead)) if len(lead) > 0 else 0.0

    return {
        "TPR": tpr,
        "FAR": far,
        "TSS": tss,
        "AUC_ROC": auc,
        "median_lead_time": median_lead,
    }


def compute_metrics_by_class(
    predictions: pd.Series,
    labels: pd.Series,
    class_series: pd.Series,
    events: Any,
) -> Dict[str, Dict[str, float]]:
    """Break down TPR/FAR/median lead time by GOES class (B/C/M/X)."""
    result: Dict[str, Dict[str, float]] = {}
    goes_classes = ["B", "C", "M", "X"]

    events_df = events if isinstance(events, pd.DataFrame) else pd.DataFrame()

    for cls in goes_classes:
        mask = class_series.fillna("").str.startswith(cls)
        pred_cls = predictions[mask]
        lab_cls = labels[mask]

        if mask.sum() == 0:
            result[cls] = {"TPR": 0.0, "FAR": 0.0, "median_lead_time": 0.0, "N_events": 0}
            continue

        pred_arr = np.asarray(pred_cls, dtype=int)
        lab_arr = np.asarray(lab_cls, dtype=int)

        tp = int(((pred_arr == 1) & (lab_arr == 1)).sum())
        fp = int(((pred_arr == 1) & (lab_arr == 0)).sum())
        fn = int(((pred_arr == 0) & (lab_arr == 1)).sum())
        tn = int(((pred_arr == 0) & (lab_arr == 0)).sum())

        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        far = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        if not events_df.empty and "goes_class" in events_df.columns:
            cls_events = events_df[events_df["goes_class"].fillna("").str.startswith(cls)]
            lead = cls_events["lead_time_min"].dropna().to_numpy(dtype=float)
        else:
            lead = np.array([])

        result[cls] = {
            "TPR": tpr,
            "FAR": far,
            "median_lead_time": float(np.median(lead)) if len(lead) > 0 else 0.0,
            "N_events": int(mask.sum()),
        }

    return result
