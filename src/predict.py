# --- src/predict.py ---
import os, sys, re, json, traceback
import numpy as np, pandas as pd, joblib
from src.data_preprocessing import preprocess

# Ensure unpickling can resolve Trainer
try:
    from src.train_model_full import Trainer  # noqa: F401
except Exception:
    pass

# ---- Project-root aware paths ----
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR     = os.path.join(PROJECT_ROOT, "data")
ART          = os.path.join(PROJECT_ROOT, "artifacts")

CLASSIFIER_PATH         = os.path.join(ART, 'classifier_trainer.pkl')
LABEL_ENCODER_PATH      = os.path.join(ART, 'label_encoder.pkl')
SUBMIT_MAP_PATH         = os.path.join(ART, 'map_label_to_submission_int.pkl')
FEATURE_COLS_PATH       = os.path.join(ART, 'feature_columns.json')
REG_GLOBAL_PATH         = os.path.join(ART, 'regressor_global.pkl')
REG_PER_ITEM_PATH       = os.path.join(ART, 'regressors_per_item.pkl')
REG_CAT_MAPS_PATH       = os.path.join(ART, 'regressor_cat_mappings.pkl')
RAW_TO_NUMERIC_MAP_PATH = os.path.join(ART, 'raw_to_numeric_map.pkl')
MEMO_MAP_PATH           = os.path.join(ART, 'memorization_map.pkl')

TFIDF_PATH = os.path.join(ART, 'tfidf.pkl')
SVD_PATH   = os.path.join(ART, 'svd.pkl')

REQ_COLS = ['id', 'MasterItemNo', 'QtyShipped']


# ---------------------------
# Helpers
# ---------------------------
def _safe_load(path, name):
    if not os.path.exists(path):
        print(f"[predict] ❌ missing artifact: {name} -> {path}")
        return None
    try:
        obj = joblib.load(path)
        print(f"[predict] ✅ loaded: {name}")
        return obj
    except Exception:
        print(f"[predict] ❌ failed to load {name} from {path}:\n{traceback.format_exc()}")
        return None

def _load_json(path):
    try:
        with open(path,'r',encoding='utf-8') as f:
            return json.load(f)
    except Exception:
        print(f"[predict] ⚠️ could not read JSON: {path}")
        return None

def _norm_text(s: str) -> str:
    s = str(s).lower()
    s = re.sub(r'[^a-z0-9]+', ' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s

def _build_features(df):
    """
    Inference-time builder:
    - Try TF-IDF + SVD using artifacts/tfidf.pkl & artifacts/svd.pkl
    - Always add basic features
    - Return a wide DataFrame; later we align columns to feature_columns.json
    """
    from src.features import add_basic_features
    Xb = add_basic_features(df)
    X  = Xb.reset_index(drop=True).copy()

    try:
        # Only attempt text if artifacts exist
        if os.path.exists(TFIDF_PATH) and os.path.exists(SVD_PATH):
            from src.features import transform_text_pipeline
            Xt = transform_text_pipeline(df, text_col='ItemDescription')  # np.ndarray
            if hasattr(Xt, 'shape') and Xt.shape[1] > 0:
                for i in range(Xt.shape[1]):
                    X[f'svd_{i}'] = Xt[:, i]
            print(f"[predict] text features added: {Xt.shape[1]} SVD dims")
        else:
            print("[predict] ℹ️ tfidf/svd artifacts not found; using basic features only.")
    except Exception:
        print("[predict] ⚠️ transform_text_pipeline failed; proceeding with basic features only.")
        print(traceback.format_exc())

    return X

def _align_cols(X):
    cols = _load_json(FEATURE_COLS_PATH)
    if not cols:
        print("[predict] ⚠️ feature_columns.json missing; using raw columns (may hurt predictions).")
        return X
    missing = [c for c in cols if c not in X.columns]
    for c in missing:
        X[c] = 0
    extra = [c for c in X.columns if c not in cols]
    if extra:
        X = X.drop(columns=extra)
    print(f"[predict] feature alignment -> +{len(missing)} missing filled, -{len(extra)} extra dropped, final={X.shape[1]}")
    return X[cols]

def _enc_reg(X, maps):
    X_enc = X.copy()
    obj = X_enc.select_dtypes(include=['object','category']).columns.tolist()
    for c in obj:
        X_enc[c] = X_enc[c].astype(str).fillna('__MISSING__')
        if c in maps:
            uniq = maps[c]
            X_enc[c] = X_enc[c].apply(lambda v: int(uniq.index(str(v))) if str(v) in uniq else len(uniq))
        else:
            X_enc[c], _ = pd.factorize(X_enc[c]); X_enc[c] = X_enc[c].astype(int)
    return X_enc

def _validate(sub):
    if list(sub.columns) != REQ_COLS:
        raise ValueError(f"Submission columns must be {REQ_COLS}, found {list(sub.columns)}")
    pd.to_numeric(sub['MasterItemNo'], errors='raise')
    pd.to_numeric(sub['QtyShipped'], errors='raise')
    if sub['id'].isna().any():
        raise ValueError("'id' has NaN")

def _train_stats(train_path=os.path.join(DATA_DIR, 'train.csv')):
    g_med = 1.0; per_item = {}; mode_item = None
    if not os.path.exists(train_path):
        print(f"[predict] ⚠️ train.csv not found at {train_path}; qty fallback=1.0, no per-item medians.")
        return g_med, per_item, mode_item
    try:
        df = pd.read_csv(train_path, usecols=['MasterItemNo','QtyShipped'])
        mi = pd.to_numeric(df['MasterItemNo'], errors='coerce')
        qt = pd.to_numeric(df['QtyShipped'], errors='coerce')
        if not qt.dropna().empty:
            m = qt.median()
            if pd.notna(m): g_med = float(m)
        ok = df[['MasterItemNo','QtyShipped']].copy()
        ok['mi'] = pd.to_numeric(ok['MasterItemNo'], errors='coerce')
        ok['q']  = pd.to_numeric(ok['QtyShipped'], errors='coerce')
        ok = ok.dropna()
        if not ok.empty:
            per_item = ok.groupby('mi')['q'].median().to_dict()
        if not mi.dropna().empty:
            md = mi.dropna().astype(int).mode()
            if not md.empty: mode_item = int(md.iloc[0])
    except Exception:
        print("[predict] ⚠️ failed to compute train stats:")
        print(traceback.format_exc())
    print(f"[predict] train stats -> global_median_qty={g_med}, per_item_keys={len(per_item)}, mode_item={mode_item}")
    return g_med, per_item, mode_item

def _map_labels(preds_raw, lab2int, raw2num, train_mode):
    out=[]; hit_raw=0; hit_map=0; numeric_parse=0
    for s in preds_raw:
        s=str(s)
        if s in raw2num: out.append(int(raw2num[s])); hit_raw+=1; continue
        if s in lab2int: out.append(int(lab2int[s])); hit_map+=1; continue
        m=re.search(r'-?\d+', s)
        if m: out.append(int(m.group())); numeric_parse+=1
        else: out.append(None)
    fb = train_mode if train_mode is not None else 0
    out=[fb if v is None else v for v in out]
    uniq=len(set(out))
    print(f"[predict] label→numeric coverage -> raw2num:{hit_raw}, map_label:{hit_map}, parsed:{numeric_parse}, uniq_after:{uniq}")
    if uniq==1 and list(set(out))[0]==0 and train_mode is not None:
        out=[int(train_mode)]*len(out)
        print("[predict] all mapped to 0; replaced with train-mode MasterItemNo.")
    return [int(v) for v in out]


# ---------------------------
# Main prediction
# ---------------------------
def predict_on_test(test_csv=os.path.join(DATA_DIR, 'test.csv')):
    if not os.path.exists(test_csv):
        raise FileNotFoundError(test_csv)

    # Load artifacts
    trainer = _safe_load(CLASSIFIER_PATH, 'classifier_trainer.pkl')
    le      = _safe_load(LABEL_ENCODER_PATH, 'label_encoder.pkl')
    lab2int = _safe_load(SUBMIT_MAP_PATH, 'map_label_to_submission_int.pkl') or {}
    reg_g   = _safe_load(REG_GLOBAL_PATH, 'regressor_global.pkl')
    per_it  = _safe_load(REG_PER_ITEM_PATH, 'regressors_per_item.pkl') or {}
    cat_map = _safe_load(REG_CAT_MAPS_PATH, 'regressor_cat_mappings.pkl') or {}
    raw2num = _safe_load(RAW_TO_NUMERIC_MAP_PATH, 'raw_to_numeric_map.pkl') or {}
    memo    = _safe_load(MEMO_MAP_PATH, 'memorization_map.pkl') or {}

    if le is not None:
        print(f"[predict] label_encoder classes: {len(getattr(le, 'classes_', []))}")
    print(f"[predict] memo keys: {len(memo)}")

    g_med, per_item_med, train_mode = _train_stats(os.path.join(DATA_DIR, 'train.csv'))

    # Data
    df_test = pd.read_csv(test_csv)
    df_test = preprocess(df_test)
    if 'id' not in df_test.columns:
        df_test = df_test.reset_index().rename(columns={'index':'id'})
        df_test['id'] = df_test['id'].astype(int) + 1

    # --- Memorization lookup keys
    desc_key      = df_test.get('ItemDescription', pd.Series(['']*len(df_test))).map(_norm_text)
    uom_series    = df_test.get('UOM', pd.Series(['']*len(df_test))).astype(str).str.lower().fillna('')
    desc_uom_key  = desc_key + ' || ' + uom_series

    override_raw = [None]*len(df_test)
    override_qty = [None]*len(df_test)

    memo_hits = 0
    if memo:
        for i in range(len(df_test)):
            k1 = str(desc_uom_key.iloc[i]) if ' || ' in desc_uom_key.iloc[i] else None
            k2 = str(desc_key.iloc[i]) if desc_key.iloc[i] else None
            hit = None
            if k1 and k1 in memo:
                hit = memo[k1]
            elif k2 and k2 in memo:
                hit = memo[k2]
            if hit:
                override_raw[i] = str(hit.get('raw_item', '')).strip()
                oq = hit.get('qty_med', None)
                try:
                    override_qty[i] = float(oq) if oq is not None and np.isfinite(float(oq)) else None
                except Exception:
                    override_qty[i] = None
                memo_hits += 1
    print(f"[predict] memorization overrides: {memo_hits} rows")

    # Features
    X = _build_features(df_test)
    X = _align_cols(X)

    # Classification
    if trainer is None or not hasattr(trainer,'predict_classifier'):
        print("[predict] ⚠️ trainer missing -> using zeros for encoded classes.")
        enc = np.zeros(len(X), dtype=int)
    else:
        try:
            enc = np.asarray(trainer.predict_classifier(X)).astype(int)
        except Exception:
            print("[predict] ❌ trainer.predict_classifier failed -> zeros")
            print(traceback.format_exc())
            enc = np.zeros(len(X), dtype=int)

    # Decode to raw labels safely
    if le is not None:
        try:
            if len(le.classes_) > 0:
                enc = np.clip(enc, 0, len(le.classes_) - 1)
            raw = [str(x).strip() for x in le.inverse_transform(enc)]
        except Exception:
            print("[predict] ⚠️ inverse_transform failed; falling back to stringified integers.")
            raw = [str(int(x)) for x in enc]
    else:
        raw = [str(int(x)) for x in enc]

    # Apply memorization raw-label overrides
    for i, r_override in enumerate(override_raw):
        if r_override:
            raw[i] = r_override

    print(f"[predict] encoded_classes_unique={len(np.unique(enc))}, raw_labels_unique={len(set(raw))}")

    # Map raw labels -> numeric MasterItemNo for submission
    mi_int = _map_labels(raw, lab2int, raw2num, train_mode)

    # Regression
    Xr = _enc_reg(X, cat_map)
    qty=[]
    for i, r in enumerate(raw):
        # start with memo qty if available
        q = override_qty[i]
        if q is None and r in per_it:
            try:
                q = float(per_it[r].predict(Xr.iloc[[i]])[0])
            except Exception:
                q = None
        if q is None and reg_g is not None:
            try:
                q = float(reg_g.predict(Xr.iloc[[i]])[0])
            except Exception:
                q = None
        if q is None:
            q = per_item_med.get(mi_int[i], g_med)
        if not (isinstance(q,(int,float)) and np.isfinite(q)):
            q = g_med
        qty.append(max(0.0, float(np.round(q,1))))

    out = pd.DataFrame({
        'id': df_test['id'].astype(int),
        'MasterItemNo': pd.Series(mi_int, dtype='float').fillna(train_mode if train_mode is not None else 0).astype(int),
        'QtyShipped':   pd.Series(qty, dtype='float').fillna(g_med).astype(float)
    })

    print(f"[predict] MasterItemNo unique={out['MasterItemNo'].nunique()} "
          f"(mode={out['MasterItemNo'].mode().iloc[0] if not out['MasterItemNo'].mode().empty else 'NA'})")
    print(f"[predict] QtyShipped unique={out['QtyShipped'].nunique()} "
          f"min={out['QtyShipped'].min():.1f}, max={out['QtyShipped'].max():.1f}")

    _validate(out)
    return out


if __name__=='__main__':
    try:
        df = predict_on_test(os.path.join(DATA_DIR,'test.csv'))
        out_dir = os.path.join(PROJECT_ROOT,'submission')
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir,'submission.csv')
        df.to_csv(out_path, index=False)
        print(f"Wrote {out_path}")
    except Exception:
        print('[predict] Unhandled exception:', traceback.format_exc()); sys.exit(1)
