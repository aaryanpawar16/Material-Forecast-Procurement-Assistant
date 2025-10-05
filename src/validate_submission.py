#!/usr/bin/env python3
"""
CTAI – Submission Validator (FINAL)

Validates strict schema & ID coverage:
- Columns (and order): id, MasterItemNo, QtyShipped
- MasterItemNo & QtyShipped are numeric only
- Submission IDs exactly match test IDs
- Optional WARNs vs train ranges
"""
import sys, os, argparse
import pandas as pd
import numpy as np

REQUIRED_COLS = ["id", "MasterItemNo", "QtyShipped"]

def fail(msg: str) -> None:
    print(f"[VALIDATION ERROR] {msg}")
    sys.exit(1)

def warn(msg: str) -> None:
    print(f"[WARN] {msg}")

def validate_schema(df: pd.DataFrame, name: str) -> None:
    cols = list(df.columns)
    if cols != REQUIRED_COLS:
        fail(f"{name} must have EXACT columns (and order): {REQUIRED_COLS}. Found: {cols}")
    if df["id"].isna().any():
        fail(f"{name}: 'id' contains missing values.")
    try:
        _ = pd.to_numeric(df["MasterItemNo"], errors="raise")
        _ = pd.to_numeric(df["QtyShipped"], errors="raise")
    except Exception:
        fail(f"{name}: 'MasterItemNo' and 'QtyShipped' must be strictly numeric (no blanks/strings/NaN).")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submission", required=True, help="Path to submission CSV")
    ap.add_argument("--test", required=True, help="Path to test CSV (for id check)")
    ap.add_argument("--train", default=None, help="Optional train CSV (warn on range outliers)")
    args = ap.parse_args()

    if not os.path.exists(args.submission):
        fail(f"Submission not found: {args.submission}")
    if not os.path.exists(args.test):
        fail(f"Test CSV not found: {args.test}")

    sub = pd.read_csv(args.submission)
    test = pd.read_csv(args.test)

    validate_schema(sub, "Submission")

    if "id" not in test.columns:
        fail("Test CSV missing required 'id' column.")
    sub_ids = pd.Index(pd.to_numeric(sub["id"], errors="coerce").astype(int))
    test_ids = pd.Index(pd.to_numeric(test["id"], errors="coerce").astype(int))

    missing_in_sub = test_ids.difference(sub_ids)
    extra_in_sub = sub_ids.difference(test_ids)

    if len(missing_in_sub) > 0:
        fail(f"Submission is missing {len(missing_in_sub)} id(s) from test. Example: {list(missing_in_sub[:10])}")
    if len(extra_in_sub) > 0:
        fail(f"Submission has {len(extra_in_sub)} extra id(s) not present in test. Example: {list(extra_in_sub[:10])}")

    if args.train and os.path.exists(args.train):
        try:
            train = pd.read_csv(args.train)
            if "MasterItemNo" in train.columns:
                tr_item_num = pd.to_numeric(train["MasterItemNo"], errors="coerce")
                i_min, i_max = float(np.nanmin(tr_item_num)), float(np.nanmax(tr_item_num))
                s_min, s_max = float(np.nanmin(sub["MasterItemNo"])), float(np.nanmax(sub["MasterItemNo"]))
                if s_min < i_min or s_max > i_max:
                    warn(f"MasterItemNo outside train range [{i_min}, {i_max}]: submission range = [{s_min}, {s_max}]")
            if "QtyShipped" in train.columns:
                tr_qty = pd.to_numeric(train["QtyShipped"], errors="coerce")
                q_min, q_max = float(np.nanmin(tr_qty)), float(np.nanmax(tr_qty))
                s_qmin, s_qmax = float(np.nanmin(sub["QtyShipped"])), float(np.nanmax(sub["QtyShipped"]))
                if s_qmin < 0:
                    warn("Submission QtyShipped contains negatives; clipping may occur in scoring.")
                if s_qmax > max(q_max, 1e6):
                    warn(f"Submission QtyShipped has very large values (>{max(q_max,1e6)}). Double-check scaling.")
        except Exception as e:
            warn(f"Train sanity checks skipped: {e}")

    if sub["MasterItemNo"].nunique() == 1:
        warn("All MasterItemNo predictions are identical. Likely a broken classifier.")
    if sub["QtyShipped"].nunique() == 1:
        warn("All QtyShipped predictions are identical. Likely a broken regressor.")

    print("OK: submission is schema-compliant and id set matches test.")
    sys.exit(0)

if __name__ == "__main__":
    main()
