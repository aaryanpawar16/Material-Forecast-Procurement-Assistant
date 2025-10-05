#!/usr/bin/env python3
"""
CTAI — Material Forecast & Procurement Assistant (no sidebar)
Sections:
  • Local Validation (autoloads data/val_ground_truth.csv & submission/val_submission.csv; shows scores)
  • Vendor Lookup (Stage 3)
  • Procurement Outputs & Gantt (Stage 4)
  • Procurement Plan (Stage 5)
  • Procurement Requests (Stage 6)
  • Quick Actions

Notes:
  - No baseline prediction button.
  - No sidebar. Uses main area only.
  - Reads artifacts/ and data/ from project root, as requested.
"""

import os
import json
import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error

# Optional vendor scrapers (best-effort import)
try:
    from src.vendor_scraper import simple_search_scrape, scrape_indiamart  # type: ignore
except Exception:
    simple_search_scrape = None
    scrape_indiamart = None

# ---------------------------
# Paths / Setup
# ---------------------------
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = Path(PROJECT_ROOT) / "data"
SUB_DIR  = Path(PROJECT_ROOT) / "submission"
VENDOR_JSON = Path(PROJECT_ROOT) / "vendor_data" / "vendors.json"

GT_PATH  = DATA_DIR / "val_ground_truth.csv"
VS_PATH  = SUB_DIR / "val_submission.csv"

PROC_DIR = Path(PROJECT_ROOT) / "procurement"
PROC_TASKS = PROC_DIR / "procurement_tasks.csv"
GANTT_PNG  = PROC_DIR / "gantt_chart_fast.png"
GANTT_HTML = PROC_DIR / "gantt_chart.html"
PLAN_CSV   = PROC_DIR / "procurement_plan.csv"
PLAN_MD    = PROC_DIR / "procurement_plan_summary.md"
REQUESTS   = PROC_DIR / "requests.json"

DATA_DIR.mkdir(exist_ok=True, parents=True)
SUB_DIR.mkdir(exist_ok=True, parents=True)
PROC_DIR.mkdir(exist_ok=True, parents=True)

st.set_page_config(page_title="CTAI Procurement Assistant", layout="wide")
st.title("CTAI — Material Forecast & Procurement Assistant")

# ============================================================
# Helpers
# ============================================================
def compute_scores(y_true_item, y_pred_item, y_true_qty, y_pred_qty):
    acc = accuracy_score(y_true_item, y_pred_item)
    f1  = f1_score(y_true_item, y_pred_item, average='macro')
    mae = mean_absolute_error(y_true_qty, y_pred_qty)
    qty_range = float(np.nanmax(y_true_qty) - np.nanmin(y_true_qty))
    reg_score = 1.0 if qty_range == 0 or np.isnan(qty_range) else 1.0 - max(0.0, min(1.0, mae / qty_range))
    final = 0.25*acc + 0.25*f1 + 0.5*reg_score
    return acc, f1, mae, reg_score, final

def try_load_csv(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as e:
        st.error(f"Failed to read {path}: {e}")
        return None

# ============================================================
# Section: Local Validation (no sidebar, auto-evaluate)
# ============================================================
st.header("🧪 Local Validation (val_ground_truth vs val_submission)")

# Inline uploaders ONLY if files missing
c_up1, c_up2 = st.columns(2)
with c_up1:
    if not GT_PATH.exists():
        up_gt = st.file_uploader("Upload data/val_ground_truth.csv", type=["csv"], key="gt")
        if up_gt:
            pd.read_csv(up_gt).to_csv(GT_PATH, index=False)
            st.success(f"Saved {GT_PATH}")
with c_up2:
    if not VS_PATH.exists():
        up_vs = st.file_uploader("Upload submission/val_submission.csv", type=["csv"], key="vs")
        if up_vs:
            pd.read_csv(up_vs).to_csv(VS_PATH, index=False)
            st.success(f"Saved {VS_PATH}")

gt = try_load_csv(GT_PATH)
vs = try_load_csv(VS_PATH)

ct1, ct2 = st.columns(2)
with ct1:
    st.subheader("val_ground_truth.csv")
    if gt is None:
        st.warning(f"Missing: {GT_PATH}")
    else:
        st.dataframe(gt.head(50), use_container_width=True)
        st.caption(f"Rows: {len(gt):,}")
with ct2:
    st.subheader("val_submission.csv")
    if vs is None:
        st.warning(f"Missing: {VS_PATH}")
    else:
        st.dataframe(vs.head(50), use_container_width=True)
        st.caption(f"Rows: {len(vs):,}")

st.markdown("---")

st.subheader("Validation Scores")
if gt is not None and vs is not None:
    try:
        merged = gt.merge(vs, on="id", suffixes=("_true", "_pred"))
        if merged.empty:
            st.error("No matching ids between ground truth and submission.")
        else:
            acc, f1, mae, rscore, final = compute_scores(
                merged["MasterItemNo_true"].astype(str),
                merged["MasterItemNo_pred"].astype(str),
                merged["QtyShipped_true"].astype(float),
                merged["QtyShipped_pred"].astype(float),
            )
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Accuracy", f"{acc:.4f}")
            m2.metric("F1 (macro)", f"{f1:.4f}")
            m3.metric("MAE", f"{mae:.3f}")
            m4.metric("Regression score", f"{rscore:.4f}")
            m5.metric("Final score", f"{final:.4f}")

            with st.expander("Merged preview (first 100 rows)"):
                st.dataframe(merged.head(100), use_container_width=True)

            # quick warnings
            issues = []
            if merged["MasterItemNo_pred"].nunique() == 1:
                issues.append("All MasterItemNo predictions are identical.")
            if merged["QtyShipped_pred"].nunique() == 1:
                issues.append("All QtyShipped predictions are identical.")
            if issues:
                st.warning(" / ".join(issues))
    except KeyError as e:
        st.error(f"Missing required columns: {e}. Expected: id, MasterItemNo, QtyShipped in both files.")
    except Exception as e:
        st.error(f"Evaluation failed: {e}")
else:
    st.info("Provide both files to compute scores.")

st.markdown("---")

# ============================================================
# Section: Vendor Lookup (Stage 3)
# ============================================================
st.header("Vendor Lookup (Stage 3)")

def _get_top_submission_items(path=SUB_DIR / "submission.csv", topn=5):
    if not path.exists():
        return []
    try:
        sub = pd.read_csv(path)
        return sub["MasterItemNo"].value_counts().head(topn).index.astype(str).tolist()
    except Exception:
        return []

def _build_item_desc_map(path=DATA_DIR / "train.csv"):
    if not path.exists():
        return {}
    try:
        df = pd.read_csv(path, usecols=["MasterItemNo", "ItemDescription"])
        df["MasterItemNo_str"] = df["MasterItemNo"].astype(str).str.strip()
        df["ItemDescription"] = df["ItemDescription"].fillna("").astype(str)
        grouped = df.groupby("MasterItemNo_str")["ItemDescription"].agg(
            lambda s: s.mode().iloc[0] if not s.mode().empty else s.iloc[0]
        )
        return grouped.to_dict()
    except Exception:
        return {}

# --- FORCED quick items (always shown first, exactly what you asked)
FORCED_QUICK_ITEMS = ["511", "303", "50", "258", "411"]

top_items = _get_top_submission_items()
item_desc_map = _build_item_desc_map()

# Merge forced + auto top items (no duplicates, forced first)
seen = set()
ordered_items = []
for it in FORCED_QUICK_ITEMS + top_items:
    s = str(it).strip()
    if s not in seen:
        seen.add(s)
        ordered_items.append(s)

# Build button labels (show first ~5 words of description if we have it)
def _short_label(itm):
    desc = item_desc_map.get(itm, f"Item {itm}")
    short = " ".join(str(desc).split()[:5])
    return f"{itm} — {short}" if short else f"{itm}"

quick_labels = [(itm, _short_label(itm)) for itm in ordered_items]

# Small helper to run search from a keyword
def _run_vendor_search(keyword, fallback_item=None):
    results = []
    try:
        if scrape_indiamart:
            results = scrape_indiamart(keyword, max_results=8)
        if not results and simple_search_scrape:
            results = simple_search_scrape(keyword, max_results=8)
    except Exception:
        results = []

    # Fallback to local vendors.json, optionally filtered by item
    if not results and VENDOR_JSON.exists():
        try:
            jd = json.loads(VENDOR_JSON.read_text(encoding="utf-8"))
            if fallback_item is not None:
                target = str(fallback_item)
                results = [
                    v for entry in jd.get("items", [])
                    if str(entry.get("MasterItemNo")) == target
                    for v in entry.get("vendors", [])
                ]
            else:
                results = jd.get("vendors", []) or jd.get("items", [])
        except Exception:
            results = []

    if results:
        st.success(f"Found {len(results)} vendor(s)")
        try:
            st.dataframe(pd.DataFrame(results), use_container_width=True)
        except Exception:
            st.json(results)
    else:
        st.warning("No vendor results found for that keyword.")

# --- Quick Search buttons
if quick_labels:
    st.markdown("**Quick Search**")
    cols = st.columns(min(len(quick_labels), 5))  # up to 5 buttons per row
    for i, (itm, lab) in enumerate(quick_labels):
        if cols[i % 5].button(lab, key=f"quick_{itm}"):
            # Prefer searching with the best known description; if missing, use item id
            keyword = item_desc_map.get(itm, itm)
            _run_vendor_search(keyword, fallback_item=itm)

# --- Manual search
st.markdown("Manual search:")
keyword = st.text_input("Enter item keyword or ID")
if st.button("Search vendors"):
    _run_vendor_search(keyword.strip(), fallback_item=None)

# ============================================================
# Section: Procurement Outputs & Gantt (Stage 4)
# ============================================================
st.header("Procurement Outputs (Stage 4)")
c1, c2, c3 = st.columns(3)

if PROC_TASKS.exists():
    try:
        c1.download_button(
            "Download procurement_tasks.csv",
            data=PROC_TASKS.read_bytes(),
            file_name="procurement_tasks.csv",
        )
    except Exception:
        c1.info("Could not attach procurement CSV for download.")
else:
    c1.warning("procurement_tasks.csv not found")

if GANTT_PNG.exists():
    c2.image(str(GANTT_PNG), caption="Gantt (static)", use_container_width=True)
else:
    c2.info("gantt_chart_fast.png not found")

if GANTT_HTML.exists():
    if c3.button("Embed Gantt chart"):
        try:
            import streamlit.components.v1 as components
            components.html(GANTT_HTML.read_text(encoding="utf-8"), height=700, scrolling=True)
        except Exception as e:
            c3.error(f"Embed failed: {e}")
else:
    c3.info("procurement/gantt_chart.html not found")

st.markdown("---")
# ============================================================
# Section: Procurement Plan (Stage 5)
# ============================================================
st.header("Procurement Plan (Stage 5)")

if PLAN_CSV.exists():
    try:
        df_plan = pd.read_csv(PLAN_CSV)

        with st.expander("📋 View Procurement Plan (click to expand)", expanded=False):
            st.dataframe(
                df_plan,
                use_container_width=True,
                height=250,  # compact height
            )

        st.download_button(
            "⬇️ Download procurement_plan.csv",
            data=PLAN_CSV.read_bytes(),
            file_name="procurement_plan.csv",
        )

    except Exception as e:
        st.error(f"Failed to load procurement_plan.csv: {e}")
else:
    st.info("procurement_plan.csv not found")

if PLAN_MD.exists():
    try:
        with st.expander("📝 Summary", expanded=False):
            st.markdown(PLAN_MD.read_text(encoding="utf-8"))
    except Exception as e:
        st.error(f"Failed to load plan summary: {e}")
else:
    st.info("procurement_plan_summary.md not found")


# ============================================================
# Section: Procurement Requests (Stage 6)
# ============================================================
st.header("Procurement Requests (Stage 6 prototype)")

def load_requests() -> list[dict]:
    if not REQUESTS.exists():
        return []
    try:
        raw = json.loads(REQUESTS.read_text(encoding="utf-8"))
    except Exception:
        return []
    if isinstance(raw, dict):
        if 'requests' in raw and isinstance(raw['requests'], list):
            raw = raw['requests']
        elif 'data' in raw and isinstance(raw['data'], list):
            raw = raw['data']
        else:
            raw = [raw]
    norm = []
    for item in raw:
        if isinstance(item, dict):
            norm.append(item)
        else:
            try:
                parsed = json.loads(item) if isinstance(item, str) else {"value": item}
                norm.append(parsed if isinstance(parsed, dict) else {"value": parsed})
            except Exception:
                norm.append({"value": item})
    # ensure id + status
    max_id = 0
    for r in norm:
        if 'id' not in r:
            max_id += 1
            r['id'] = max_id
        else:
            try:
                r['id'] = int(r['id'])
                max_id = max(max_id, r['id'])
            except Exception:
                max_id += 1
                r['id'] = max_id
        r.setdefault('status', 'Pending')
    return norm

def save_requests(reqs: list[dict]):
    REQUESTS.write_text(json.dumps(reqs, indent=2, default=str), encoding="utf-8")

with st.form("request_form"):
    item = st.text_input("Item")
    qty = st.number_input("Quantity", 1, value=1)
    needed_by = st.date_input("Needed by", value=datetime.date.today() + datetime.timedelta(days=30))
    notes = st.text_area("Notes")
    submitted = st.form_submit_button("Submit request")
    if submitted:
        reqs = load_requests()
        next_id = max([r.get('id', 0) for r in reqs] + [0]) + 1
        new = {
            "id": next_id, "item": item, "qty": int(qty),
            "needed_by": str(needed_by), "notes": notes,
            "status": "Pending", "created_at": str(datetime.datetime.now())
        }
        reqs.append(new)
        save_requests(reqs)
        st.success(f"Request #{new['id']} submitted")

reqs = load_requests()
if reqs:
    try:
        st.dataframe(pd.DataFrame(reqs), use_container_width=True)
    except Exception:
        pass

    for i, r in enumerate(reqs):
        c1, c2, c3 = st.columns([2, 2, 4])
        req_id = r.get('id', f'row_{i}')
        c1.write(f"Req #{req_id}")
        c2.write(r.get('status', 'Pending'))

        def _update_status(new_status):
            for rr in reqs:
                if rr.get('id') == req_id:
                    rr['status'] = new_status
            save_requests(reqs)
            st.success(f"Request #{req_id} {new_status.lower()}.")

        if c3.button("Approve", key=f"approve_{req_id}"):
            _update_status("Approved")
        if c3.button("Reject", key=f"reject_{req_id}"):
            _update_status("Rejected")
else:
    st.info("No requests yet")

st.markdown("---")

# ============================================================
# Quick Actions
# ============================================================
st.header("Quick Actions")
qa1, qa2, qa3 = st.columns(3)
if qa1.button("Generate procurement tasks"):
    os.system(f"{os.sys.executable} {PROC_DIR / 'generate_procurement_tasks_from_predictions.py'}")
    st.success("Generated procurement_tasks.csv")
if qa2.button("Generate procurement plan"):
    os.system(f"{os.sys.executable} {PROC_DIR / 'generate_procurement_plan.py'}")
    st.success("Generated procurement_plan.csv & summary")
if qa3.button("Generate Gantt"):
    os.system(f"{os.sys.executable} {PROC_DIR / 'generate_gantt_integrated.py'}")
    st.success("Generated integrated Gantt")
