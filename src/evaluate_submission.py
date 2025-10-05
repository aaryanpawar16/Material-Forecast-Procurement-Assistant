import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, confusion_matrix

REQUIRED_COLS = ["id", "MasterItemNo", "QtyShipped"]

def _validate_schema(df: pd.DataFrame, name: str) -> None:
    cols = list(df.columns)
    if cols != REQUIRED_COLS:
        raise ValueError(
            f"{name} must have EXACT columns (and order): {REQUIRED_COLS}.\nFound: {cols}"
        )
    if df["id"].isna().any():
        raise ValueError(f"{name}: 'id' contains missing values.")
    try:
        _ = pd.to_numeric(df["MasterItemNo"], errors="raise")
        _ = pd.to_numeric(df["QtyShipped"], errors="raise")
    except Exception:
        raise ValueError(f"{name}: 'MasterItemNo' and 'QtyShipped' must be strictly numeric.")

def compute_scores(y_true_item, y_pred_item, y_true_qty, y_pred_qty):
    acc = accuracy_score(y_true_item, y_pred_item)
    f1 = f1_score(y_true_item, y_pred_item, average='macro')
    mae = mean_absolute_error(y_true_qty, y_pred_qty)
    qty_range = float(np.nanmax(y_true_qty) - np.nanmin(y_true_qty))
    if not np.isfinite(qty_range) or qty_range == 0.0:
        reg_score = 1.0
    else:
        norm_mae = np.clip(mae / qty_range, 0.0, 1.0)
        reg_score = 1.0 - float(norm_mae)
    final = 0.25 * float(acc) + 0.25 * float(f1) + 0.50 * float(reg_score)
    return {
        "accuracy": float(acc),
        "f1_macro": float(f1),
        "mae": float(mae),
        "reg_score": float(reg_score),
        "final_score": float(final),
    }

def evaluate(ground_truth_csv: str, submission_csv: str, show_confusion_topk: int = 10) -> dict:
    if not os.path.exists(ground_truth_csv):
        raise FileNotFoundError(f"Ground truth not found: {ground_truth_csv}")
    if not os.path.exists(submission_csv):
        raise FileNotFoundError(f"Submission not found: {submission_csv}")

    gt = pd.read_csv(ground_truth_csv)
    sub = pd.read_csv(submission_csv)

    _validate_schema(gt, "Ground truth")
    _validate_schema(sub, "Submission")

    merged = gt.merge(sub, on="id", suffixes=("_true", "_pred"), how="inner")
    if len(merged) == 0:
        raise ValueError("No overlapping ids between ground truth and submission.")

    y_true_item = pd.to_numeric(merged["MasterItemNo_true"], errors="coerce").astype(int)
    y_pred_item = pd.to_numeric(merged["MasterItemNo_pred"], errors="coerce").astype(int)
    y_true_qty  = pd.to_numeric(merged["QtyShipped_true"], errors="coerce").astype(float)
    y_pred_qty  = pd.to_numeric(merged["QtyShipped_pred"], errors="coerce").astype(float)

    scores = compute_scores(y_true_item, y_pred_item, y_true_qty, y_pred_qty)

    try:
        cm = confusion_matrix(y_true_item, y_pred_item)
        labels = np.unique(np.concatenate([y_true_item, y_pred_item]))
        confusions = []
        for i, true_lbl in enumerate(labels):
            for j, pred_lbl in enumerate(labels):
                if i == j:
                    continue
                cnt = int(cm[i, j]) if i < cm.shape[0] and j < cm.shape[1] else 0
                if cnt > 0:
                    confusions.append(((int(true_lbl), int(pred_lbl)), cnt))
        confusions.sort(key=lambda x: x[1], reverse=True)
        scores["top_confusions"] = confusions[:show_confusion_topk]
    except Exception:
        pass

    return scores

if __name__ == "__main__":
    gt_path = sys.argv[1] if len(sys.argv) > 1 else 'data/val_ground_truth.csv'
    sub_path = sys.argv[2] if len(sys.argv) > 2 else 'submission/val_submission.csv'
    try:
        res = evaluate(gt_path, sub_path)
        print("Evaluation results:")
        for k, v in res.items():
            if k == 'top_confusions':
                print(f"{k}: {v}")
            else:
                print(f"{k}: {v:.6f}")
    except Exception as e:
        print("[evaluate] ERROR:", e)
        sys.exit(1)
