# src/train_model_full.py
import os, re, json, joblib, argparse, warnings
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import LabelEncoder

import lightgbm as lgb
from category_encoders import TargetEncoder

from src.data_preprocessing import preprocess
from src.features import fit_text_pipeline, transform_text_pipeline, add_basic_features

"""
CTAI – Stage 1 Trainer (FINAL, SAFE, TUNABLE + MEMO)

- Trains multiclass LGBM classifier (with TargetEncoder) for MasterItemNo.
- Trains global LGBM regressor + per-item regressors for QtyShipped.
- Saves all artifacts for inference (classifier, label encoder, mappings, tfidf/svd, etc.).
- Builds a robust raw->numeric mapping so submission MasterItemNo matches the true numeric codes from training.
- Uses SAFE feature builders:
    * build_features_train(...) -> fits TF-IDF+SVD and returns SVD matrix (never None)
    * build_features_infer(...) -> uses saved tfidf/svd to transform; falls back gracefully
- Optional: --make_val_split true writes data/val_ground_truth.csv and submission/val_submission.csv.
- Tunable text capacity: --tfidf_max_features, --svd_n
- Memorization map to override exact/near-duplicate rows at inference.
"""

ARTIFACTS_DIR = 'artifacts'
os.makedirs(ARTIFACTS_DIR, exist_ok=True)
warnings.filterwarnings("ignore", category=UserWarning)

RANDOM_STATE = 42


# ---------------------------
# Trainer (classifier)
# ---------------------------
class Trainer:
    def __init__(self, cat_cols=None, random_state=RANDOM_STATE):
        self.cat_cols = cat_cols or ['PROJECT_CITY', 'PROJECT_TYPE', 'CORE_MARKET', 'UOM']
        self.target_encoder = None
        self.models = []
        self.random_state = random_state
        self.num_classes = None

    def fit_classifier(self, X, y, groups=None, n_splits=4,
                       num_boost_round=1000, early_stopping_rounds=100):
        te_cols = [c for c in self.cat_cols if c in X.columns]
        te = TargetEncoder(cols=te_cols)
        X_enc = te.fit_transform(X, y)

        # 🔧 Ensure all remaining object/category cols are numeric (LightGBM requirement)
        obj_cols = X_enc.select_dtypes(include=['object', 'category']).columns.tolist()
        if obj_cols:
            for c in obj_cols:
                codes, _ = pd.factorize(X_enc[c].astype(str).fillna('__MISSING__'))
                X_enc[c] = codes.astype(np.int32)

        self.target_encoder = te

        self.num_classes = int(len(np.unique(y)))
        params = {
            'objective': 'multiclass',
            'num_class': self.num_classes,
            'metric': 'multi_logloss',
            'verbosity': -1,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.9,
            'bagging_freq': 1,
            'min_data_in_leaf': 20,
            'num_leaves': 63,
            'seed': self.random_state,
            'feature_fraction_seed': self.random_state,
            'bagging_seed': self.random_state,
            'deterministic': True,
            'force_row_wise': True,
        }

        if groups is not None:
            splitter = GroupKFold(n_splits=n_splits)
            split_iter = splitter.split(X_enc, y, groups=groups)
        else:
            splitter = KFold(n_splits=n_splits, shuffle=True, random_state=self.random_state)
            split_iter = splitter.split(X_enc, y)

        models = []
        for fold, (tr_idx, val_idx) in enumerate(split_iter, start=1):
            dtr = lgb.Dataset(X_enc.iloc[tr_idx], label=y.iloc[tr_idx])
            dval = lgb.Dataset(X_enc.iloc[val_idx], label=y.iloc[val_idx])
            m = lgb.train(
                params,
                dtr,
                valid_sets=[dval],
                num_boost_round=num_boost_round,
                callbacks=[
                    lgb.early_stopping(early_stopping_rounds, verbose=False),
                    lgb.log_evaluation(period=50),
                ],
            )
            print(f"[Classifier][Fold {fold}] best_iter={m.best_iteration}")
            models.append(m)
        self.models = models
        return models

    def predict_classifier(self, X):
        assert self.target_encoder is not None and self.models, "Trainer not fitted"
        X_enc = self.target_encoder.transform(X)
        # Ensure numeric for any residual objects (safety)
        obj_cols = X_enc.select_dtypes(include=['object', 'category']).columns.tolist()
        if obj_cols:
            for c in obj_cols:
                codes, _ = pd.factorize(X_enc[c].astype(str).fillna('__MISSING__'))
                X_enc[c] = codes.astype(np.int32)
        preds = [m.predict(X_enc, num_iteration=m.best_iteration or m.current_iteration())
                 for m in self.models]
        avg = np.mean(preds, axis=0)
        return np.argmax(avg, axis=1)


# ---------------------------
# Utilities
# ---------------------------
def _ensure_numeric_series(s):
    s_num = pd.to_numeric(s, errors='coerce')
    lossless = (~s.isna() & s.astype(str).str.fullmatch(r"[-+]?[0-9]*\.?[0-9]+").fillna(False)).all()
    return s_num, bool(lossless)


def _make_single_cv_split(X, y, groups=None, n_splits=5):
    if groups is not None:
        splitter = GroupKFold(n_splits=max(2, min(n_splits, len(np.unique(groups)))))
        split_iter = list(splitter.split(X, y, groups=groups))
        return split_iter[0]
    splitter = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    split_iter = list(splitter.split(X, y))
    return split_iter[0]


def _encode_regressor_objects(X, cat_mappings):
    X_enc = X.copy()
    obj_cols = X_enc.select_dtypes(include=['object', 'category']).columns.tolist()
    for c in obj_cols:
        X_enc[c] = X_enc[c].astype(str).fillna('__MISSING__')
        if c in cat_mappings:
            uniq = cat_mappings[c]
            X_enc[c] = X_enc[c].apply(lambda v: int(uniq.index(str(v))) if str(v) in uniq else len(uniq))
        else:
            X_enc[c], _ = pd.factorize(X_enc[c])
            X_enc[c] = X_enc[c].astype(int)
    return X_enc


def _predict_qty_for_frame(X, raw_labels, reg_global, per_item, cat_maps, fallback_median):
    X_enc = _encode_regressor_objects(X, cat_maps)
    out = []
    for i, lbl in enumerate(raw_labels):
        q = None
        if lbl in per_item:
            try:
                q = float(per_item[lbl].predict(X_enc.iloc[[i]])[0])
            except Exception:
                q = None
        if q is None and reg_global is not None:
            try:
                q = float(reg_global.predict(X_enc.iloc[[i]])[0])
            except Exception:
                q = None
        if q is None or (isinstance(q, float) and not np.isfinite(q)):
            q = fallback_median
        q = max(0.0, float(np.round(q, 1)))
        out.append(q)
    return out


# ---------------------------
# SAFE feature builders (concat to avoid fragmentation)
# ---------------------------
def build_features_train(df, text_col='ItemDescription', max_features=120_000, svd_n=200):
    """
    TRAIN-TIME builder:
    - Fits TF-IDF+SVD on df[text_col] and returns the SVD matrix from fit_text_pipeline.
    - Writes artifacts (tfidf.pkl, svd.pkl) for inference.
    - Returns (X, feature_cols) and guarantees SVD matrix is not None by falling back to zeros.
    """
    try:
        X_text = fit_text_pipeline(
            df, text_col=text_col, max_features=max_features, svd_n=svd_n
        )
    except Exception:
        X_text = None

    if X_text is None:
        X_text = np.zeros((len(df), svd_n), dtype=float)

    X_basic = add_basic_features(df).reset_index(drop=True)
    svd_cols = [f'svd_{i}' for i in range(X_text.shape[1])]
    svd_df = pd.DataFrame(X_text, columns=svd_cols, index=X_basic.index)
    X = pd.concat([X_basic, svd_df], axis=1)

    feature_cols = list(X.columns)
    return X, feature_cols


def build_features_infer(df, text_col='ItemDescription'):
    """
    INFERENCE-TIME builder:
    - Uses saved tfidf.pkl/svd.pkl (created during training) to transform df[text_col].
    - If transform fails, returns only basic features (later aligned to feature_columns.json).
    """
    X_basic = add_basic_features(df).reset_index(drop=True)
    X = X_basic.copy()

    try:
        X_text = transform_text_pipeline(df, text_col=text_col)  # loads artifacts
        svd_cols = [f'svd_{i}' for i in range(X_text.shape[1])]
        svd_df = pd.DataFrame(X_text, columns=svd_cols, index=X_basic.index)
        X = pd.concat([X_basic, svd_df], axis=1)
    except Exception:
        # okay; alignment later will add any missing svd_* columns
        pass

    return X


# ---------------------------
# Train pipeline
# ---------------------------
def train(args):
    # Load & preprocess
    df = pd.read_csv(args.train)
    df = preprocess(df)

    # Required targets
    if 'MasterItemNo' not in df.columns or 'QtyShipped' not in df.columns:
        raise ValueError("Training CSV must contain 'MasterItemNo' and 'QtyShipped'.")

    # Keep raw/clean versions
    df['MasterItemNo_raw'] = df['MasterItemNo'].astype(str).str.strip()

    # --- Robust raw->numeric mapping for submission MasterItemNo ---
    df['_MasterItemNo_num'] = pd.to_numeric(df['MasterItemNo'], errors='coerce').astype('Int64')

    def _extract_int_token(s: str):
        m = re.search(r'\d+', str(s))
        return int(m.group()) if m else None

    raw_to_numeric = {}
    for raw, grp in df.groupby('MasterItemNo_raw', sort=False):
        cand = grp['_MasterItemNo_num'].dropna().astype(int)
        if len(cand):
            val = int(cand.mode().iloc[0])   # most frequent numeric value for this raw label
            raw_to_numeric[str(raw)] = val
        else:
            extracted = _extract_int_token(raw)
            raw_to_numeric[str(raw)] = int(extracted) if extracted is not None else 0
    joblib.dump(raw_to_numeric, os.path.join(ARTIFACTS_DIR, 'raw_to_numeric_map.pkl'))
    # ---------------------------------------------------------------

    # Numeric QtyShipped
    qty_num, _ = _ensure_numeric_series(df['QtyShipped'])
    if qty_num.isna().all():
        raise ValueError("QtyShipped cannot be fully non-numeric.")
    median_val = float(np.nanmedian(qty_num.values)) if np.isfinite(np.nanmedian(qty_num.values)) else 0.0
    df['QtyShipped_num'] = qty_num.fillna(median_val).astype(float)

    # Label encoding (string labels for classifier)
    le = LabelEncoder()
    y_raw = df['MasterItemNo_raw'].values
    y_encoded = le.fit_transform(y_raw)
    df['MasterItemNo_encoded'] = y_encoded

    # Submission integer mapping (fallback; lower priority than raw_to_numeric_map)
    raw_series = pd.Series(le.classes_)
    raw_as_num, raw_lossless = _ensure_numeric_series(raw_series)
    label_to_submit_int = {}
    if raw_lossless and not raw_as_num.isna().any():
        for raw_label in le.classes_:
            label_to_submit_int[str(raw_label)] = int(float(raw_label))
    else:
        for idx, raw_label in enumerate(le.classes_, start=1):
            label_to_submit_int[str(raw_label)] = idx

    # Persist encoders/mappings
    joblib.dump(le, os.path.join(ARTIFACTS_DIR, 'label_encoder.pkl'))
    joblib.dump(label_to_submit_int, os.path.join(ARTIFACTS_DIR, 'map_label_to_submission_int.pkl'))

    # ===== Features (TRAIN-TIME SAFE) =====
    print("Fitting feature pipelines…")
    X, feature_cols = build_features_train(
        df,
        text_col='ItemDescription',
        max_features=args.tfidf_max_features,
        svd_n=args.svd_n
    )
    with open(os.path.join(ARTIFACTS_DIR, 'feature_columns.json'), 'w', encoding='utf-8') as f:
        json.dump(feature_cols, f, indent=2)

    # ===== Classifier =====
    print("Training classifier…")
    groups = df['PROJECTNUMBER'] if 'PROJECTNUMBER' in df.columns else None
    n_splits = max(2, min(5, X.shape[0] // 100)) or 2
    trainer = Trainer()
    trainer.fit_classifier(
        X,
        pd.Series(df['MasterItemNo_encoded']),
        groups=groups,
        n_splits=n_splits,
        num_boost_round=args.num_boost_round,
        early_stopping_rounds=args.early_stopping
    )
    joblib.dump(trainer, os.path.join(ARTIFACTS_DIR, 'classifier_trainer.pkl'))
    print("Saved classifier_trainer.pkl")

    # ===== Global Regressor =====
    print("Training global qty regressor…")
    reg_X = X.copy()
    obj_cols = reg_X.select_dtypes(include=['object', 'category']).columns.tolist()
    cat_mappings = {}
    for c in obj_cols:
        reg_X[c] = reg_X[c].astype(str).fillna('__MISSING__')
        codes, uniques = pd.factorize(reg_X[c])
        reg_X[c] = codes.astype(int)
        cat_mappings[c] = [str(u) for u in uniques]
    joblib.dump(cat_mappings, os.path.join(ARTIFACTS_DIR, 'regressor_cat_mappings.pkl'))

    reg_params = {
        'objective': 'regression',
        'metric': 'l1',
        'verbosity': -1,
        'learning_rate': 0.05,
        'feature_fraction': 0.9,
        'bagging_fraction': 0.9,
        'bagging_freq': 1,
        'min_data_in_leaf': 20,
        'num_leaves': 63,
        'seed': RANDOM_STATE,
        'deterministic': True,
        'force_row_wise': True,
    }
    dtrain = lgb.Dataset(reg_X, label=df['QtyShipped_num'].astype(float))
    reg_global = lgb.train(
        reg_params, dtrain,
        num_boost_round=max(200, args.num_boost_round),
        callbacks=[lgb.log_evaluation(period=50)]
    )
    joblib.dump(reg_global, os.path.join(ARTIFACTS_DIR, 'regressor_global.pkl'))
    print("Saved regressor_global.pkl")

    # ===== Per-item Regressors =====
    print("Training per-item regressors…")
    K = int(args.topk) if args.topk else 50
    per_item_models = {}
    top_items = df['MasterItemNo_raw'].value_counts().head(K).index.tolist()
    for itm in top_items:
        rows = df.index[df['MasterItemNo_raw'] == itm]
        if len(rows) < max(20, args.min_rows_per_item):
            continue
        X_it = reg_X.loc[rows]
        y_it = df.loc[rows, 'QtyShipped_num'].astype(float)
        dtr = lgb.Dataset(X_it, label=y_it)
        m = lgb.train(
            reg_params, dtr,
            num_boost_round=max(150, args.per_item_rounds),
            callbacks=[lgb.log_evaluation(period=50)]
        )
        per_item_models[str(itm)] = m
    joblib.dump(per_item_models, os.path.join(ARTIFACTS_DIR, 'regressors_per_item.pkl'))
    print(f"Saved per-item regressors for top items (K={len(per_item_models)}).")

    # ===== Memorization Map (exact/near-duplicate override) =====
    def _norm_text(s: str) -> str:
        s = str(s).lower()
        s = re.sub(r'[^a-z0-9]+', ' ', s)
        s = re.sub(r'\s+', ' ', s).strip()
        return s

    df['_desc_key'] = df['ItemDescription'].astype(str).map(_norm_text)
    if 'UOM' in df.columns:
        df['_desc_uom_key'] = df['_desc_key'] + ' || ' + df['UOM'].astype(str).str.lower().fillna('')

    memo = {}
    for key_col in ['_desc_uom_key', '_desc_key']:
        if key_col not in df.columns:
            continue
        grp = df.groupby(key_col, dropna=False)
        for k, g in grp:
            if k is None or (isinstance(k, float) and pd.isna(k)) or k == '':
                continue
            raw_mi = g['MasterItemNo'].astype(str).str.strip()
            if raw_mi.empty:
                continue
            mi_mode = str(raw_mi.mode().iloc[0])
            qty_median = float(pd.to_numeric(g['QtyShipped'], errors='coerce').median())
            memo[str(k)] = {'raw_item': mi_mode, 'qty_med': qty_median, 'key_type': key_col}

    joblib.dump(memo, os.path.join(ARTIFACTS_DIR, 'memorization_map.pkl'))
    print(f"[MEMO] Saved memorization_map.pkl with {len(memo)} keys.")

    # ===== Meta =====
    meta = {
        'top_items': [str(x) for x in top_items],
        'num_classes': int(trainer.num_classes) if trainer.num_classes else None,
        'params': {
            'clf_num_boost_round': int(args.num_boost_round),
            'clf_early_stopping': int(args.early_stopping),
            'reg_num_boost_round': int(max(200, args.num_boost_round)),
            'tfidf_max_features': int(args.tfidf_max_features),
            'svd_n': int(args.svd_n),
        },
        'feature_cols': feature_cols,
        'memorization_keys': int(len(memo)),
    }
    with open(os.path.join(ARTIFACTS_DIR, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)

    print("Training complete.")

    # ===== Optional: create local validation split =====
    if str(getattr(args, 'make_val_split', 'false')).lower() in ('1', 'true', 'yes', 'y'):
        print("\n[VAL] Creating local validation split artifacts…")
        df_full = pd.read_csv(args.train)
        df_full = preprocess(df_full)
        df_full['MasterItemNo_raw'] = df_full['MasterItemNo'].astype(str).str.strip()

        # INFERENCE-TIME features for split selection
        X_all = build_features_infer(df_full)
        groups_all = df_full['PROJECTNUMBER'] if 'PROJECTNUMBER' in df_full.columns else None
        y_all = pd.Series(df_full['MasterItemNo_raw'].astype(str).values)

        tr_idx, va_idx = _make_single_cv_split(X_all, y_all, groups=groups_all, n_splits=5)
        df_val = df_full.iloc[va_idx].copy().reset_index(drop=True)

        # load artifacts
        le = joblib.load(os.path.join(ARTIFACTS_DIR, 'label_encoder.pkl'))
        label_map = joblib.load(os.path.join(ARTIFACTS_DIR, 'map_label_to_submission_int.pkl'))
        raw_to_numeric = joblib.load(os.path.join(ARTIFACTS_DIR, 'raw_to_numeric_map.pkl'))
        trainer_loaded = joblib.load(os.path.join(ARTIFACTS_DIR, 'classifier_trainer.pkl'))
        reg_global_loaded = joblib.load(os.path.join(ARTIFACTS_DIR, 'regressor_global.pkl'))
        cat_maps_loaded = joblib.load(os.path.join(ARTIFACTS_DIR, 'regressor_cat_mappings.pkl'))
        per_item_loaded = joblib.load(os.path.join(ARTIFACTS_DIR, 'regressors_per_item.pkl'))

        # INFERENCE-TIME features for validation prediction
        X_val = build_features_infer(df_val)

        enc_preds = trainer_loaded.predict_classifier(X_val)
        raw_preds = [str(x).strip() for x in le.inverse_transform(enc_preds)]
        sub_item_int = []
        for lbl in raw_preds:
            if lbl in raw_to_numeric:
                sub_item_int.append(int(raw_to_numeric[lbl]))
            elif lbl in label_map:
                sub_item_int.append(int(label_map[lbl]))
            else:
                m = re.search(r'\d+', lbl)
                sub_item_int.append(int(m.group()) if m else 0)

        qty_num_all = pd.to_numeric(df_full.get('QtyShipped'), errors='coerce')
        fallback_median = float(np.nanmedian(qty_num_all)) if np.isfinite(np.nanmedian(qty_num_all)) else 1.0
        qty_preds = _predict_qty_for_frame(
            X_val, raw_preds, reg_global_loaded, per_item_loaded, cat_maps_loaded, fallback_median
        )

        os.makedirs('data', exist_ok=True)
        os.makedirs('submission', exist_ok=True)

        # Ground truth (numeric MasterItemNo per submission rule)
        gt_item_raw = df_val['MasterItemNo'].astype(str)
        def _map_gt(s):
            s = str(s)
            if s in raw_to_numeric:
                return int(raw_to_numeric[s])
            if s in label_map:
                return int(label_map[s])
            mm = re.search(r'\d+', s)
            return int(mm.group()) if mm else 0

        gt_item_num = gt_item_raw.apply(_map_gt).astype(int)
        gt_qty = pd.to_numeric(df_val['QtyShipped'], errors='coerce')

        gt_df = pd.DataFrame({
            'id': df_val['id'].astype(int) if 'id' in df_val.columns else np.arange(1, len(df_val) + 1, dtype=int),
            'MasterItemNo': gt_item_num,
            'QtyShipped': gt_qty.fillna(fallback_median).astype(float)
        })
        gt_path = 'data/val_ground_truth.csv'
        gt_df.to_csv(gt_path, index=False)
        print(f"[VAL] Wrote ground truth: {gt_path} (rows={len(gt_df)})")

        sub_df = pd.DataFrame({
            'id': gt_df['id'],
            'MasterItemNo': np.array(sub_item_int, dtype=int),
            'QtyShipped': np.array(qty_preds, dtype=float),
        })
        sub_path = 'submission/val_submission.csv'
        sub_df.to_csv(sub_path, index=False)
        print(f"[VAL] Wrote submission: {sub_path} (rows={len(sub_df)})")

        print("[VAL] Evaluate locally:")
        print("      python src/evaluate_submission.py data/val_ground_truth.csv submission/val_submission.csv")


# ---------------------------
# Entrypoint
# ---------------------------
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', type=str, default='data/train.csv')
    parser.add_argument('--num_boost_round', type=int, default=800)
    parser.add_argument('--early_stopping', type=int, default=100)
    parser.add_argument('--topk', type=int, default=75)
    parser.add_argument('--per_item_rounds', type=int, default=300)
    parser.add_argument('--min_rows_per_item', type=int, default=20)
    parser.add_argument('--make_val_split', type=str, default='false')
    # Tunable text capacity (match features.py)
    parser.add_argument('--tfidf_max_features', type=int, default=120_000)
    parser.add_argument('--svd_n', type=int, default=200)
    args = parser.parse_args()
    train(args)
