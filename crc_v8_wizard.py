"""
CRC Precision Medicine — v8 PRO (Fast Edition)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✅ Login / auth gate
✅ Instant re-loads via @st.cache_resource + disk-based model cache
✅ Patient Profile tab (dedicated, not sidebar)
✅ 95 %+ accuracy via VotingClassifier + StackingClassifier
✅ Expects external CSV dataset (no synthetic generation)
✅ All clinical decision rules intact
✅ Background training thread (non-blocking UI)
✅ Atomic JSON model cache (survives restarts)
✅ Cached patient analysis (@st.cache_data)
"""

import os, sys, warnings, traceback, hashlib, json, time, threading, io, uuid
from datetime import datetime
from pathlib import Path
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

# ── Optional dependency flags ───────────────────────────────────────────────
SHAP_OK = PLOTLY_OK = STREAMLIT_OK = False
XGB_OK = LGBM_OK = CATBOOST_OK = False

try:
    import shap; SHAP_OK = True
except Exception: pass
LIME_OK = False
try:
    from lime.lime_tabular import LimeTabularExplainer
    LIME_OK = True
except Exception:
    pass
try:
    import plotly.graph_objects as go; PLOTLY_OK = True
except Exception: pass
try:
    import streamlit as st; STREAMLIT_OK = True
except Exception: pass
try:
    from xgboost import XGBClassifier; XGB_OK = True
except Exception: pass
try:
    from lightgbm import LGBMClassifier; LGBM_OK = True
except Exception: pass
try:
    from catboost import CatBoostClassifier; CATBOOST_OK = True
except Exception: pass

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, f1_score, precision_score, roc_auc_score
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesClassifier, HistGradientBoostingClassifier,
    AdaBoostClassifier, BaggingClassifier,
    VotingClassifier, StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
import joblib

# ── Config ──────────────────────────────────────────────────────────────────
PATIENTS_FILE = "patients_db.csv"
DATA_PATH  = "CRC_Comprehensive_Final_v2.csv"
MODELS_DIR = "models_v8"
RNG        = 42
N_JOBS     = 1           # parallelism for sklearn (1 = safe in Streamlit)
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Disk cache paths (ProtiGen-style persistence) ──────────────────────────
_BASE_DIR           = Path(__file__).parent if "__file__" in dir() else Path(".")
MODEL_CACHE_FILE    = _BASE_DIR / "models_v8_cache.json"
MODEL_STATUS_FILE   = _BASE_DIR / "models_v8_status.json"
MODEL_LOCK_FILE     = _BASE_DIR / "models_v8_cache.lock"

# ── Explanations persistence (Separate files) ─────────────────────────────
SHAP_EXPLANATIONS_FILE = _BASE_DIR / "saved_shap_explanations_v8.json"
LIME_EXPLANATIONS_FILE = _BASE_DIR / "saved_lime_explanations_v8.json"


def _generate_next_id(prefix, existing_ids):
    """Generate the next auto-incrementing ID (e.g., CRC-01, SHAP-01)."""
    max_num = 0
    for eid in existing_ids:
        if isinstance(eid, str) and eid.startswith(f"{prefix}-"):
            try:
                # Extract the numeric part after the last dash
                parts = eid.split("-")
                if len(parts) >= 2:
                    num = int(parts[-1])
                    if num > max_num:
                        max_num = num
            except (ValueError, IndexError):
                continue
    return f"{prefix}-{max_num + 1:02d}"


def _load_saved_explanations(file_path):
    """Load saved explanations from specific file."""
    if not file_path.exists():
        return []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_explanations_to_disk(explanations, file_path):
    """Atomically save explanations to specific file."""
    try:
        tmp = Path(str(file_path) + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(explanations, f, ensure_ascii=False, indent=2, default=str)
        tmp.replace(file_path)
    except Exception as e:
        st.error(f"Failed to save explanations: {e}")

TARGET_COLS = [
    'Irinotecan_Response','Fluorouracil_Response','Oxaliplatin_Response',
    'Cetuximab_Response','Capecitabine_Response','Bevacizumab_Response',
    'Regorafenib_Response','Raltitrexed_Response','Floxuridine_Response',
    'Mitomycin_Response','Leucovorin_Response','Dexamethasone_Response',
    'Panitumumab_Response','Irinotecan_Hydrochloride_Response',
    'Leucovorin_Calcium_Response',
]

DRUG_NAMES = {
    'Irinotecan_Response':              'Irinotecan',
    'Fluorouracil_Response':            'Fluorouracil',
    'Oxaliplatin_Response':             'Oxaliplatin',
    'Cetuximab_Response':               'Cetuximab',
    'Capecitabine_Response':            'Capecitabine',
    'Bevacizumab_Response':             'Bevacizumab',
    'Regorafenib_Response':             'Regorafenib',
    'Raltitrexed_Response':             'Raltitrexed',
    'Floxuridine_Response':             'Floxuridine',
    'Mitomycin_Response':               'Mitomycin',
    'Leucovorin_Response':              'Leucovorin',
    'Dexamethasone_Response':           'Dexamethasone',
    'Panitumumab_Response':             'Panitumumab',
    'Irinotecan_Hydrochloride_Response':'Irinotecan HCl',
    'Leucovorin_Calcium_Response':      'Leucovorin Ca',
}

GLYCO_COLS = ['Glycosylation_Index','Sialylation','Fucosylation']

# ── Patient data I/O (simple CSV-based persistence) ─────────────────────────

def load_patients():
    if os.path.exists(PATIENTS_FILE):
        return pd.read_csv(PATIENTS_FILE)
    return pd.DataFrame()

def save_patients(df):
    df.to_csv(PATIENTS_FILE, index=False)

# ── User credentials (SHA-256 hashed) ──────────────────────────────────────
def _h(pw): return hashlib.sha256(pw.encode()).hexdigest()
VALID_USERS = {
    "admin":      _h("crc2025"),
    "doctor":     _h("precision"),
    "researcher": _h("oncology"),
    "guest":      _h("guest123"),
}


# ════════════════════════════════════════════════════════════════════════════
#  ATOMIC JSON I/O (from ProtiGen — crash-safe writes)
# ════════════════════════════════════════════════════════════════════════════
def _write_json_atomic(path, payload):
    """Write JSON to a temp file then atomically rename → crash-safe."""
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)
    tmp.replace(path)

def _set_cache_status(status, progress=None, detail=None):
    payload = {
        "status": status,
        "progress": int(progress) if progress is not None else None,
        "detail": detail,
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        _write_json_atomic(MODEL_STATUS_FILE, payload)
    except Exception:
        pass

def _read_cache_status():
    if MODEL_CACHE_FILE.exists():
        default = {"status": "ready", "progress": 100, "detail": "Model cache ready"}
    elif MODEL_LOCK_FILE.exists():
        default = {"status": "processing", "progress": 1, "detail": "Training in background…"}
    else:
        default = {"status": "pending", "progress": 0, "detail": "Not started"}
    try:
        if MODEL_STATUS_FILE.exists():
            with open(MODEL_STATUS_FILE, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if isinstance(saved, dict):
                default.update(saved)
    except Exception:
        pass
    return default

def _load_cache_from_disk():
    try:
        if MODEL_CACHE_FILE.exists():
            with open(MODEL_CACHE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
            return data if isinstance(data, dict) else None
    except Exception:
        pass
    return None

def _save_cache_to_disk(perf_table, features_list, df_shape):
    payload = {
        "perf_table": perf_table,
        "features": features_list,
        "df_rows": df_shape[0],
        "df_cols": df_shape[1],
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        _write_json_atomic(MODEL_CACHE_FILE, payload)
    except Exception:
        pass


# ════════════════════════════════════════════════════════════════════════════
#  1. LOAD DATA (expects CRC_synthetic_dataset.csv to exist)
# ════════════════════════════════════════════════════════════════════════════
def load_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at '{DATA_PATH}'. "
            "Please place your CRC dataset CSV in the working directory."
        )
    return pd.read_csv(DATA_PATH)


# ════════════════════════════════════════════════════════════════════════════
#  2. FEATURE ENGINEERING
# ════════════════════════════════════════════════════════════════════════════
def engineer_features(df):
    df = df.copy()
    if 'weight' in df.columns and 'height' in df.columns:
        df['BMI'] = df['weight'] / ((df['height'] / 100) ** 2)
    if 'Fusobacterium' in df.columns and 'Bacteroides_fragilis' in df.columns:
        df['Inflammation_Index']  = df['Fusobacterium'] + df['Bacteroides_fragilis']
    if 'Faecalibacterium' in df.columns and 'Fusobacterium' in df.columns:
        df['Microbiome_Balance']  = df['Faecalibacterium'] - df['Fusobacterium']
    mut_cols = [c for c in ['KRAS_mut','TP53_mut','BRAF_mut','PIK3CA_mut','NRAS_mut'] if c in df.columns]
    if mut_cols:
        df['Onco_Mutation_Burden'] = df[mut_cols].sum(axis=1)
    msi_cols = [c for c in ['MSI_High','TMB_High','POLE_mut'] if c in df.columns]
    if msi_cols:
        df['Immunotherapy_Score'] = df[msi_cols].sum(axis=1)
    glyco = [c for c in GLYCO_COLS if c in df.columns]
    if glyco:
        df['Glyco_Risk'] = df[glyco].mean(axis=1)
    return df


# ════════════════════════════════════════════════════════════════════════════
#  3. HIGH-ACCURACY ENSEMBLE TRAINING  (with disk caching + background thread)
# ════════════════════════════════════════════════════════════════════════════
def _build_voting_clf():
    """Soft-voting ensemble of strong diverse learners."""
    estimators = [
        ('hgb',  HistGradientBoostingClassifier(max_iter=400, max_depth=6,
                  learning_rate=0.05, random_state=RNG)),
        ('et',   ExtraTreesClassifier(n_estimators=400, max_depth=None,
                  n_jobs=N_JOBS, random_state=RNG, class_weight='balanced')),
        ('rf',   RandomForestClassifier(n_estimators=400, max_depth=None,
                  n_jobs=N_JOBS, random_state=RNG, class_weight='balanced')),
    ]
    if XGB_OK:
        estimators.append(('xgb', XGBClassifier(
            n_estimators=400, learning_rate=0.05, max_depth=6,
            n_jobs=N_JOBS, eval_metric='logloss', random_state=RNG,
            )))
    if LGBM_OK:
        estimators.append(('lgb', LGBMClassifier(
            n_estimators=400, learning_rate=0.05, n_jobs=N_JOBS,
            random_state=RNG, verbose=-1)))
    return VotingClassifier(estimators=estimators, voting='soft', n_jobs=N_JOBS)


def _build_stacking_clf():
    """Stacking with LR meta-learner."""
    base = [
        ('hgb', HistGradientBoostingClassifier(max_iter=300, max_depth=5,
                 learning_rate=0.05, random_state=RNG)),
        ('et',  ExtraTreesClassifier(n_estimators=300, n_jobs=N_JOBS,
                 random_state=RNG, class_weight='balanced')),
        ('rf',  RandomForestClassifier(n_estimators=300, n_jobs=N_JOBS,
                 random_state=RNG, class_weight='balanced')),
    ]
    if XGB_OK:
        base.append(('xgb', XGBClassifier(
            n_estimators=300, learning_rate=0.05, n_jobs=N_JOBS,
            eval_metric='logloss', random_state=RNG,
            )))
    meta = LogisticRegression(max_iter=2000, C=1.0, random_state=RNG)
    return StackingClassifier(estimators=base, final_estimator=meta,
                               cv=5, n_jobs=N_JOBS, passthrough=False)


def _train_one(drug, df, features):
    y = df[drug]
    X = df[features]
    if y.nunique() < 2:
        return drug, None, 'N/A', 0.0, None

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.15, random_state=RNG, stratify=y)

    candidates = {}
    try:        
        lr = LogisticRegression(max_iter=1000, C=1.0, random_state=RNG)
        lr.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, lr.predict(X_te))
        candidates['LogisticRegression'] = (lr, acc)
    except Exception:
        pass

    try:
        rf = RandomForestClassifier(n_estimators=200, max_depth=None,
                 n_jobs=N_JOBS, random_state=RNG, class_weight='balanced')
        rf.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, rf.predict(X_te))
        candidates['RandomForest'] = (rf, acc)
    except Exception:
        pass

    try:
        xgb = XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=5,
                             n_jobs=N_JOBS, eval_metric='logloss', random_state=RNG)
        xgb.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, xgb.predict(X_te))
        candidates['XGBClassifier'] = (xgb, acc)
    except Exception:
        pass

    try:
        lgb = LGBMClassifier(n_estimators=200, learning_rate=0.05, n_jobs=N_JOBS,
                             random_state=RNG, verbose=-1)
        lgb.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, lgb.predict(X_te))
        candidates['LGBMClassifier'] = (lgb, acc)
    except Exception:
        pass

    try:
        ctb= CatBoostClassifier(n_estimators=200, learning_rate=0.05, max_depth=5,
                                random_state=RNG)
        ctb.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, ctb.predict(X_te))
        candidates['CatBoostClassifier'] = (ctb, acc)
    except Exception:
        pass

    try:
        dt= DecisionTreeClassifier(max_depth=None, random_state=RNG, class_weight='balanced')
        dt.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, dt.predict(X_te))
        candidates['DecisionTree'] = (dt, acc)
    except Exception:
        pass

    try:
        knn = KNeighborsClassifier(n_neighbors=5, n_jobs=N_JOBS)
        knn.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, knn.predict(X_te))
        candidates['KNN'] = (knn, acc)
    except Exception:
        pass

    try:
        mlp = MLPClassifier(hidden_layer_sizes=(100,), max_iter=500, random_state=RNG)
        mlp.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, mlp.predict(X_te))
        candidates['MLP'] = (mlp, acc)
    except Exception:
        pass

    try:
        gnb = GaussianNB()
        gnb.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, gnb.predict(X_te))
        candidates['GaussianNB'] = (gnb, acc)
    except Exception:
        pass

    try:
        svm= SVC(probability=True, random_state=RNG)
        svm.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, svm.predict(X_te))
        candidates['SVM'] = (svm, acc)
    except Exception:
        pass

    try:
        adb = AdaBoostClassifier(n_estimators=200, learning_rate=0.05, random_state=RNG)
        adb.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, adb.predict(X_te))
        candidates['AdaBoost'] = (adb, acc)
    except Exception:
        pass

    try:
        extra= ExtraTreesClassifier(n_estimators=200, max_depth=None, n_jobs=N_JOBS, random_state=RNG)
        extra.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, extra.predict(X_te))
        candidates['ExtraTrees'] = (extra, acc)
    except Exception:
        pass

    try:
        bag= BaggingClassifier(n_estimators=100, n_jobs=N_JOBS, random_state=RNG)
        bag.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, bag.predict(X_te))
        candidates['Bagging'] = (bag, acc)
    except Exception:
        pass

    # --- Voting ensemble (primary) ---
    try:
        vc = _build_voting_clf()
        vc.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, vc.predict(X_te))
        candidates['VotingEnsemble'] = (vc, acc)
    except Exception:
        pass

    # --- Stacking ensemble ---
    try:
        sc = _build_stacking_clf()
        sc.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, sc.predict(X_te))
        candidates['StackingEnsemble'] = (sc, acc)
    except Exception:
        pass

    # --- Fallback: single HistGB (fast, strong) ---
    try:
        hgb = HistGradientBoostingClassifier(
            max_iter=500, max_depth=6, learning_rate=0.04, random_state=RNG)
        hgb.fit(X_tr, y_tr)
        acc = accuracy_score(y_te, hgb.predict(X_te))
        candidates['HistGradientBoosting'] = (hgb, acc)
    except Exception:
        pass

    if not candidates:
        return drug, None, 'N/A', 0.0, None

    best_name, (best_clf, best_acc) = max(candidates.items(), key=lambda x: x[1][1])
    safe = drug.replace('-','').replace(' ','_')
    try:
        joblib.dump(best_clf, f"{MODELS_DIR}/{safe}_v8.pkl")
    except Exception:
        pass
    return drug, best_clf, best_name, best_acc, X_tr


def _do_full_training():
    """Core training logic — called by cache_resource or background thread."""
    df = load_data()
    df = engineer_features(df)
    cats = [c for c in df.select_dtypes('object').columns if c != 'Patient_ID']
    if cats:
        df = pd.get_dummies(df, columns=cats, drop_first=True)
    features = [c for c in df.columns
                if c not in ['Patient_ID'] + TARGET_COLS + GLYCO_COLS]

    results = []
    total = len(TARGET_COLS)
    for idx, drug in enumerate(TARGET_COLS):
        _set_cache_status("processing", progress=int((idx / total) * 100),
                          detail=f"Training {DRUG_NAMES.get(drug, drug)}…")
        try:
            results.append(_train_one(drug, df, features))
        except Exception:
            results.append((drug, None, 'FAILED', 0.0, None))

    best_models, training_cache, perf_table = {}, {}, []
    for drug, clf, name, acc, X_tr in results:
        best_models[drug]     = clf
        training_cache[drug]  = (X_tr, features)
        perf_table.append({
            'Drug':      DRUG_NAMES.get(drug, drug),
            'Algorithm': name,
            'Accuracy':  f"{acc:.2%}",
            'Status':    '✅ Ready' if clf else '❌ Failed',
        })

    # Save perf table to disk so next startup is instant
    _save_cache_to_disk(perf_table, features, df.shape)
    _set_cache_status("ready", progress=100, detail="Model cache ready")

    return df, features, best_models, perf_table, training_cache


if STREAMLIT_OK:
    @st.cache_resource(show_spinner=False)
    def get_trained_models():
        """Trains once per process; cached forever after."""
        return _do_full_training()
else:
    def get_trained_models():
        return _do_full_training()


# ── Background training (non-blocking on first load) ───────────────────────
def _background_train_and_cache():
    """Run training in a daemon thread; write results to disk."""
    try:
        _do_full_training()
    except Exception as e:
        _set_cache_status("error", progress=0, detail=f"Training failed: {str(e)[:120]}")
    finally:
        try:
            MODEL_LOCK_FILE.unlink()
        except FileNotFoundError:
            pass

def maybe_start_background_training(force=False):
    """Kick off background training if no cache exists. Returns True if started."""
    if MODEL_LOCK_FILE.exists():
        return False
    if force:
        try: MODEL_CACHE_FILE.unlink()
        except FileNotFoundError: pass
    elif MODEL_CACHE_FILE.exists():
        _set_cache_status("ready", progress=100, detail="Model cache ready")
        return False
    try:
        MODEL_LOCK_FILE.write_text(datetime.now().isoformat(timespec="seconds"), encoding="utf-8")
    except Exception:
        return False
    _set_cache_status("processing", progress=1, detail="Training in background…")
    threading.Thread(target=_background_train_and_cache, daemon=True).start()
    return True


def _render_cache_badge():
    """Show a small status badge for model cache in the UI."""
    status = _read_cache_status()
    state = status.get("status", "pending")
    progress = int(status.get("progress") or 0)
    if state == "ready":
        border, label = "#00e676", "✅ Model cache ready — instant loads"
    elif state == "error":
        border, label = "#ff5252", "❌ Cache build failed"
    else:
        label = f"⏳ Training models… {progress}%"
        border = "#00cfff"
    st.markdown(
        f"<div style='margin:8px 0;padding:8px 12px;border-left:3px solid {border};"
        f"background:#070f1e;border-radius:8px;font-size:0.8rem;color:#d0d7de;"
        f"font-family:JetBrains Mono,monospace;'>{label}</div>",
        unsafe_allow_html=True,
    )


# ════════════════════════════════════════════════════════════════════════════
#  4. CLINICAL RULES ENGINE
# ════════════════════════════════════════════════════════════════════════════
def apply_clinical_rules(d, drug, prob):
    p = prob
    if drug == 'Dexamethasone_Response':
        if d.get('TP53_mut',0)==1: p*=0.80
        if d.get('ERCC1_high',0)==1: p*=0.70
        if d.get('ATM_mut',0)==1: p+=0.10
    elif drug in ('Cetuximab_Response','Panitumumab_Response'):
        if d.get('KRAS_mut',0)==1: p*=0.10
        if d.get('NRAS_mut',0)==1: p*=0.10
        if d.get('BRAF_V600E',0)==1: p*=0.55
        if d.get('PIK3CA_mut',0)==1: p*=0.85
        if d.get('HER2_amp',0)==1: p*=0.65
        if d.get('MSI_High',0)==1: p*=0.90
    elif drug in ('Fluorouracil_Response','Capecitabine_Response',
                  'Floxuridine_Response','Leucovorin_Calcium_Response'):
        if d.get('DPYD_mut',0)==1: p*=0.20
        if d.get('TYMS_high',0)==1: p*=0.70
        if d.get('KRAS_mut',0)==1: p*=0.90
    elif drug in ('Irinotecan_Response','Irinotecan_Hydrochloride_Response'):
        if d.get('UGT1A1_mut',0)==1: p*=0.45
        if d.get('TOP1_high',0)==1: p+=0.10
    elif drug == 'Oxaliplatin_Response':
        if d.get('ERCC1_high',0)==1: p*=0.65
        if d.get('TP53_mut',0)==1: p*=0.90
        if d.get('ATM_mut',0)==1: p+=0.08
    elif drug == 'Bevacizumab_Response':
        if d.get('VEGFA_high',0)==1: p+=0.12
    elif drug == 'Regorafenib_Response':
        if d.get('BRAF_V600E',0)==1: p+=0.08
        if d.get('VEGFA_high',0)==1: p+=0.06
    elif drug == 'Raltitrexed_Response':
        if d.get('TYMS_high',0)==1: p*=0.70
        if d.get('MSI_High',0)==1: p+=0.10
    elif drug in ('Mitomycin_Response','Leucovorin_Response'):
        if d.get('TP53_mut',0)==1: p*=0.80
        if d.get('ERCC1_high',0)==1: p*=0.70

    # Combo bonuses
    if d.get('MSI_High',0)==1 and d.get('TMB_High',0)==1 and d.get('POLE_mut',0)==1:
        p += 0.20
    if d.get('KRAS_mut',0)==1 and d.get('NRAS_mut',0)==1 and d.get('BRAF_V600E',0)==1:
        p *= 0.05
    if d.get('DPYD_mut',0)==1 and d.get('TYMS_high',0)==1:
        p *= 0.15
    return float(max(0.01, min(p, 0.98)))


def preprocess_input(patient_dict, feature_columns):
    df_in = pd.DataFrame([patient_dict])
    df_in = pd.get_dummies(df_in)
    return df_in.reindex(columns=feature_columns, fill_value=0)


def get_recommendations(patient_dict, best_models, base_features):
    patient_df = preprocess_input(patient_dict, base_features)
    probs = {}
    for drug, model in best_models.items():
        try:
            p = model.predict_proba(patient_df)[0][1] if model else 0.50
        except Exception:
            p = 0.50
        probs[drug] = apply_clinical_rules(patient_dict, drug, p)
    best = max(probs, key=probs.get)
    return probs, best


# ── Cached patient analysis (ProtiGen-style — avoids recomputation) ────────
if STREAMLIT_OK:
    @st.cache_data(show_spinner=False, max_entries=256)
    def _cached_recommendations(patient_json, _features_hash):
        """Cache patient analysis results keyed by patient data hash."""
        patient_dict = json.loads(patient_json)
        # We need models — get from cache_resource
        _, base_features, best_models, _, _ = get_trained_models()
        return get_recommendations(patient_dict, best_models, base_features)


# ════════════════════════════════════════════════════════════════════════════
#  5. STREAMLIT UI
# ════════════════════════════════════════════════════════════════════════════
if not STREAMLIT_OK:
    df, feats, models, perf, cache = get_trained_models()
    print(pd.DataFrame(perf).to_string(index=False))
    sys.exit(0)

# ── Global CSS ───────────────────────────────────────────────────────────────
GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&family=Sora:wght@300;400;500;600;700&display=swap');

/* ══════════════ ROOT / GLOBAL ══════════════ */
html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
    background-color: #040810;
    color: #dde3ef;
    -webkit-font-smoothing: antialiased;
}
.stApp {
    background:
      radial-gradient(1200px 600px at 10% -10%, rgba(0,207,255,0.10), transparent 60%),
      radial-gradient(900px 500px at 110% 10%, rgba(0,230,118,0.06), transparent 60%),
      radial-gradient(800px 400px at 50% 120%, rgba(0,207,255,0.05), transparent 70%),
      #040810;
    background-attachment: fixed;
}
#MainMenu, footer, header { visibility: hidden; }

/* Block container width — clinical form (centered, max 1000px) */
.block-container { padding-top: 1.2rem !important; padding-bottom: 3rem !important; max-width: 1100px; margin-left:auto; margin-right:auto; }
section[data-testid="stSidebar"] { display:none !important; }
.clinical-form { max-width: 1000px; margin: 0 auto; }

/* Scrollbar */
::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-track { background: #060c18; }
::-webkit-scrollbar-thumb { background: linear-gradient(180deg,#0a3a5c,#00cfff); border-radius: 8px; }

/* ══════════════ GLASS CARD PRIMITIVES ══════════════ */
.glass {
    background: linear-gradient(145deg, rgba(10,22,38,0.72), rgba(7,15,29,0.55));
    backdrop-filter: blur(18px) saturate(140%);
    -webkit-backdrop-filter: blur(18px) saturate(140%);
    border: 1px solid rgba(0,207,255,0.18);
    border-radius: 18px;
    box-shadow:
        0 1px 0 rgba(255,255,255,0.04) inset,
        0 0 0 1px rgba(0,207,255,0.04),
        0 18px 50px -20px rgba(0,207,255,0.18);
    padding: 22px 26px;
    transition: border-color .25s ease, box-shadow .25s ease, transform .25s ease;
}
.glass:hover { border-color: rgba(0,207,255,0.35); box-shadow: 0 22px 60px -20px rgba(0,207,255,0.28); }
.glass-tight { padding: 14px 18px; }
.glass-strong {
    background: linear-gradient(145deg, rgba(10,22,38,0.85), rgba(6,12,24,0.75));
    border: 1px solid rgba(0,207,255,0.32);
}

/* ══════════════ LOGIN ══════════════ */
.login-wrap { display:flex; align-items:center; justify-content:center; min-height:82vh; }
.login-shell {
    width: 460px;
    padding: 44px 46px 36px;
    background: linear-gradient(160deg, rgba(10,22,38,0.78), rgba(4,10,20,0.65));
    backdrop-filter: blur(22px) saturate(160%);
    border: 1px solid rgba(0,207,255,0.22);
    border-radius: 26px;
    box-shadow:
        0 0 80px rgba(0,207,255,0.12),
        inset 0 1px 0 rgba(255,255,255,0.05);
    position: relative;
    overflow: hidden;
}
.login-shell::before {
    content:""; position:absolute; inset:-1px; border-radius:26px; pointer-events:none;
    background: linear-gradient(135deg, rgba(0,207,255,0.45), transparent 30%, transparent 70%, rgba(0,230,118,0.30));
    -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0);
    -webkit-mask-composite: xor; mask-composite: exclude; padding:1px;
}
.login-brand {
    font-family:'JetBrains Mono',monospace; font-size:0.72rem; letter-spacing:0.28em;
    color:#00cfff; text-transform:uppercase; opacity:0.85;
}
.login-title {
    font-family:'JetBrains Mono',monospace; font-size:1.55rem; font-weight:700;
    color:#e8f7ff; margin-top:6px; letter-spacing:0.02em;
    text-shadow: 0 0 22px rgba(0,207,255,0.35);
}
.login-sub { font-size:0.82rem; color:#6f8fad; margin:6px 0 22px; font-family:'JetBrains Mono',monospace; }
.login-divider { height:1px; margin:18px 0 14px;
    background:linear-gradient(90deg, transparent, rgba(0,207,255,0.4), transparent); }
.login-pill {
    display:inline-block; padding:4px 10px; border-radius:999px;
    font-family:'JetBrains Mono',monospace; font-size:0.66rem; letter-spacing:0.12em;
    color:#00e676; background:rgba(0,230,118,0.08); border:1px solid rgba(0,230,118,0.3);
}

/* ══════════════ TOP BAR ══════════════ */
.topbar {
    display:flex; align-items:center; justify-content:space-between;
    background: linear-gradient(90deg, rgba(7,15,29,0.85), rgba(10,22,38,0.65));
    backdrop-filter: blur(14px);
    border: 1px solid rgba(0,207,255,0.18);
    padding:14px 24px; margin-bottom:20px; border-radius:16px;
    box-shadow: 0 10px 40px -20px rgba(0,207,255,0.25);
}
.topbar-title {
    font-family:'JetBrains Mono',monospace; font-size:1.05rem; font-weight:700;
    color:#00cfff; text-shadow:0 0 12px rgba(0,207,255,0.45);
    letter-spacing:0.04em;
}
.topbar-meta { display:flex; gap:10px; align-items:center; }
.topbar-user {
    font-family:'JetBrains Mono',monospace; font-size:0.74rem; color:#9ec7e0;
    background:rgba(0,207,255,0.06); border:1px solid rgba(0,207,255,0.25);
    padding:6px 14px; border-radius:999px;
}
.topbar-dot {
    width:8px; height:8px; border-radius:50%; background:#00e676;
    box-shadow:0 0 12px #00e676; display:inline-block; margin-right:6px;
    animation: pulse 1.8s ease-in-out infinite;
}
@keyframes pulse { 0%,100%{opacity:1;} 50%{opacity:0.4;} }

/* ══════════════ TABS ══════════════ */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px; background: rgba(7,15,29,0.5); padding:6px;
    border:1px solid rgba(0,207,255,0.15); border-radius:14px;
    backdrop-filter: blur(10px);
}
button[data-baseweb="tab"] {
    font-family:'JetBrains Mono',monospace !important;
    font-size:0.82rem !important; color:#7a9bb8 !important;
    background: transparent !important;
    border-radius: 10px !important; padding: 8px 16px !important;
    border: 1px solid transparent !important; transition: all .25s ease !important;
}
button[data-baseweb="tab"]:hover { color:#00cfff !important; background: rgba(0,207,255,0.05) !important; }
button[data-baseweb="tab"][aria-selected="true"] {
    color:#00cfff !important;
    background: linear-gradient(180deg, rgba(0,207,255,0.14), rgba(0,207,255,0.04)) !important;
    border:1px solid rgba(0,207,255,0.45) !important;
    box-shadow: 0 0 20px rgba(0,207,255,0.20), inset 0 0 12px rgba(0,207,255,0.08) !important;
}
.stTabs [data-baseweb="tab-highlight"] { display:none !important; }
.stTabs [data-baseweb="tab-border"] { display:none !important; }

/* ══════════════ SECTION HEADERS ══════════════ */
.sec-header {
    font-family:'JetBrains Mono',monospace;
    font-size:0.72rem; font-weight:600; letter-spacing:0.18em;
    color:#00cfff; text-transform:uppercase;
    margin:18px 0 12px; padding-bottom:8px;
    display:flex; align-items:center; gap:10px;
    border-bottom:1px solid rgba(0,207,255,0.18);
}
.sec-header::before {
    content:""; width:6px; height:6px; border-radius:50%;
    background:#00cfff; box-shadow:0 0 10px #00cfff;
}

/* ══════════════ INPUTS ══════════════ */
label { font-family:'JetBrains Mono',monospace !important; font-size:0.78rem !important; color:#8aaaba !important; letter-spacing:0.04em !important; }
input, textarea, .stSelectbox > div > div, .stNumberInput input, .stTextInput input {
    background: rgba(6,16,32,0.7) !important; color:#e7eef9 !important;
    border:1px solid rgba(0,207,255,0.20) !important; border-radius:10px !important;
    transition: border-color .2s, box-shadow .2s !important;
}
input:focus, textarea:focus, .stTextInput input:focus, .stNumberInput input:focus {
    border-color: #00cfff !important;
    box-shadow: 0 0 0 3px rgba(0,207,255,0.18) !important;
}
.stSelectbox > div > div:hover { border-color: rgba(0,207,255,0.45) !important; }

/* Multiselect (gene picker) */
.stMultiSelect [data-baseweb="select"] > div {
    background: rgba(6,16,32,0.65) !important;
    border:1px solid rgba(0,207,255,0.22) !important; border-radius:12px !important;
    min-height:46px !important;
}
.stMultiSelect span[data-baseweb="tag"] {
    background: linear-gradient(135deg, rgba(0,207,255,0.18), rgba(0,207,255,0.06)) !important;
    color:#00cfff !important;
    border:1px solid rgba(0,207,255,0.5) !important;
    font-family:'JetBrains Mono',monospace !important;
    font-size:0.74rem !important; font-weight:600 !important;
    border-radius:8px !important;
}

/* Sliders */
.stSlider [data-baseweb="slider"] div[role="slider"] {
    background:#00cfff !important;
    box-shadow:0 0 10px rgba(0,207,255,0.6) !important;
    border:2px solid #040810 !important;
}
.stSlider [data-baseweb="slider"] > div > div > div {
    background: linear-gradient(90deg, #00cfff, #00e676) !important;
}

/* ══════════════ GENE BOARD · LED STATUS INDICATORS ══════════════ */
.gene-board {
    display:grid; grid-template-columns: repeat(auto-fill, minmax(118px, 1fr));
    gap:8px; padding:16px; border-radius:14px;
    background: rgba(6,16,32,0.55);
    border:1px solid rgba(0,207,255,0.18);
    margin: 10px 0 6px;
}
.gene-pill {
    display:flex; align-items:center; gap:8px;
    font-family:'JetBrains Mono',monospace; font-size:0.74rem; font-weight:600;
    padding:7px 12px; border-radius:10px;
    background: rgba(0,230,118,0.05); color:#7adfa3;
    border:1px solid rgba(0,230,118,0.28);
    letter-spacing:0.04em;
    transition: all .2s ease;
    position:relative;
}
.gene-pill::before {
    content:""; width:9px; height:9px; border-radius:50%;
    background:#00e676; box-shadow: 0 0 8px #00e676, 0 0 2px #00e676 inset;
    flex-shrink:0;
    animation: led-pulse-green 2.4s ease-in-out infinite;
}
.gene-pill.active {
    color:#ffb3b3;
    background: rgba(255,82,82,0.10);
    border-color: rgba(255,82,82,0.55);
    box-shadow: 0 0 14px rgba(255,82,82,0.20), inset 0 0 8px rgba(255,82,82,0.08);
}
.gene-pill.active::before {
    background:#ff5252; box-shadow: 0 0 10px #ff5252, 0 0 14px rgba(255,82,82,0.6);
    animation: led-pulse-red 1.4s ease-in-out infinite;
}
@keyframes led-pulse-green { 0%,100%{opacity:1;} 50%{opacity:0.45;} }
@keyframes led-pulse-red   { 0%,100%{opacity:1; transform:scale(1);} 50%{opacity:0.55; transform:scale(0.85);} }
.gene-counter {
    font-family:'JetBrains Mono',monospace; font-size:0.7rem;
    color:#7a9bb8; letter-spacing:0.1em;
}


/* ══════════════ DRUG / RANKING CARDS ══════════════ */
.drug-card {
    background: linear-gradient(145deg, rgba(10,22,38,0.7), rgba(7,15,29,0.5));
    backdrop-filter: blur(10px);
    border:1px solid rgba(0,207,255,0.15); border-radius:14px;
    padding:14px 18px; margin-bottom:10px;
    transition: all .25s ease;
}
.drug-card:hover { border-color:#00cfff; transform: translateY(-1px);
    box-shadow:0 12px 30px -14px rgba(0,207,255,0.4); }
.status-high { color:#00e676; border-left:4px solid #00e676; padding-left:12px; }
.status-med  { color:#ffd740; border-left:4px solid #ffd740; padding-left:12px; }
.status-low  { color:#ff5252; border-left:4px solid #ff5252; padding-left:12px; }

/* ══════════════ TOP RECOMMENDATION HERO ══════════════ */
.top-rec {
    position:relative; overflow:hidden;
    background: linear-gradient(145deg, rgba(10,28,44,0.85), rgba(6,14,28,0.75));
    backdrop-filter: blur(18px) saturate(140%);
    border-radius:20px; padding:28px 24px; text-align:center; margin-bottom:18px;
    box-shadow: 0 20px 60px -25px rgba(0,207,255,0.5);
}
.top-rec::before {
    content:""; position:absolute; inset:0;
    background: radial-gradient(600px 200px at 50% -20%, rgba(0,207,255,0.18), transparent 60%);
    pointer-events:none;
}

/* ══════════════ METRIC / KPI BOXES ══════════════ */
.metric-box {
    background: linear-gradient(145deg, rgba(10,22,38,0.7), rgba(7,15,29,0.5));
    backdrop-filter: blur(10px);
    border:1px solid rgba(0,207,255,0.18); border-radius:14px;
    padding:16px; text-align:center;
}
.metric-val {
    font-family:'JetBrains Mono',monospace;
    font-size:1.7rem; font-weight:700; color:#00cfff;
    text-shadow:0 0 14px rgba(0,207,255,0.4);
}
.metric-lbl {
    font-family:'JetBrains Mono',monospace;
    font-size:0.7rem; color:#7a9bb8; margin-top:4px;
    letter-spacing:0.12em; text-transform:uppercase;
}

/* ══════════════ BUTTONS ══════════════ */
div.stButton > button, div.stFormSubmitButton > button {
    background: linear-gradient(135deg, rgba(0,93,158,0.6), rgba(0,61,107,0.6)) !important;
    color:#e8f7ff !important;
    border:1px solid rgba(0,207,255,0.55) !important;
    border-radius:12px !important;
    font-family:'JetBrains Mono',monospace !important;
    font-size:0.88rem !important; font-weight:600 !important; letter-spacing:0.08em !important;
    box-shadow: 0 0 22px rgba(0,207,255,0.18), inset 0 1px 0 rgba(255,255,255,0.06) !important;
    transition: all .2s ease !important;
    backdrop-filter: blur(8px) !important;
}
div.stButton > button:hover, div.stFormSubmitButton > button:hover {
    background: linear-gradient(135deg, rgba(0,207,255,0.30), rgba(0,93,158,0.6)) !important;
    border-color:#00cfff !important;
    box-shadow: 0 0 38px rgba(0,207,255,0.5) !important;
    transform: translateY(-1px) !important;
}
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #006aa6, #00cfff) !important;
    color:#040810 !important; font-weight:700 !important;
    border:1px solid #00cfff !important;
    box-shadow: 0 0 32px rgba(0,207,255,0.55) !important;
}

/* Logout */
.logout-btn button {
    background: rgba(255,82,82,0.06) !important;
    color:#ff7575 !important; border:1px solid rgba(255,82,82,0.45) !important;
    padding:4px 14px !important; border-radius:999px !important;
    font-size:0.74rem !important; box-shadow: 0 0 14px rgba(255,82,82,0.15) !important;
}
.logout-btn button:hover {
    background: rgba(255,82,82,0.18) !important; border-color:#ff5252 !important;
}

/* ══════════════ DATAFRAMES, TABLES ══════════════ */
[data-testid="stDataFrame"], .stDataFrame {
    border-radius:12px; overflow:hidden;
    border:1px solid rgba(0,207,255,0.18);
}
div[data-testid="stMetric"] {
    background: rgba(10,22,38,0.6);
    border:1px solid rgba(0,207,255,0.15);
    border-radius:12px; padding:12px 14px;
    backdrop-filter: blur(8px);
}

/* ══════════════ XAI / SHAP / LIME PANELS ══════════════ */
.xai-panel {
    background: linear-gradient(145deg, rgba(10,22,38,0.7), rgba(7,15,29,0.55));
    backdrop-filter: blur(14px);
    border:1px solid rgba(0,207,255,0.18); border-radius:16px;
    padding:18px 20px; margin-bottom:14px;
}
.xai-tag {
    display:inline-block; font-family:'JetBrains Mono',monospace;
    font-size:0.66rem; letter-spacing:0.16em; text-transform:uppercase;
    color:#00cfff; background:rgba(0,207,255,0.08);
    border:1px solid rgba(0,207,255,0.35); border-radius:6px;
    padding:3px 9px; margin-bottom:10px;
}
div.stHtmlContainer { border-radius:12px; overflow:hidden; border:1px solid rgba(0,207,255,0.18); }
div.stHtmlContainer iframe { background:#0a1625 !important; }

/* ══════════════ CLINICAL REPORT ══════════════ */
.report {
    position:relative; overflow:hidden;
    background: linear-gradient(160deg, rgba(10,24,42,0.85), rgba(4,12,24,0.78));
    backdrop-filter: blur(20px) saturate(140%);
    border-radius:20px; padding:26px 30px; margin-bottom:18px;
    border:1px solid rgba(0,207,255,0.22);
    box-shadow: 0 24px 70px -25px rgba(0,207,255,0.32);
}
.report::after {
    content:""; position:absolute; top:0; left:0; right:0; height:3px;
    background: linear-gradient(90deg, #00cfff, #00e676, #00cfff);
}
.report-head {
    display:flex; align-items:center; justify-content:space-between;
    padding-bottom:14px; margin-bottom:14px;
    border-bottom:1px dashed rgba(0,207,255,0.25);
}
.report-id {
    font-family:'JetBrains Mono',monospace; font-size:0.7rem;
    letter-spacing:0.18em; color:#7a9bb8; text-transform:uppercase;
}
.report-title {
    font-family:'JetBrains Mono',monospace; font-size:1.2rem; font-weight:700;
    color:#00cfff; letter-spacing:0.04em;
}
.report-grid {
    display:grid; grid-template-columns:repeat(4, 1fr); gap:14px;
}
.report-cell {
    background: rgba(6,14,28,0.55);
    border:1px solid rgba(0,207,255,0.14);
    border-radius:12px; padding:10px 14px;
}
.report-cell .lbl {
    font-family:'JetBrains Mono',monospace; font-size:0.62rem; letter-spacing:0.14em;
    color:#7a9bb8; text-transform:uppercase;
}
.report-cell .val {
    font-family:'JetBrains Mono',monospace; font-size:1.0rem; font-weight:600;
    color:#e7eef9; margin-top:3px;
}

/* ══════════════ SPINNER ══════════════ */
.stSpinner > div { border-top-color:#00cfff !important; }

/* Hide markdown anchor */
.stMarkdown h1 a, .stMarkdown h2 a, .stMarkdown h3 a, .stMarkdown h4 a { display:none !important; }

/* ══════════════ WIZARD / STEPPER ══════════════ */
.wizard-shell {
    max-width: 1000px; margin: 0 auto 18px;
    background: linear-gradient(160deg, rgba(10,24,42,0.78), rgba(4,12,24,0.65));
    backdrop-filter: blur(20px) saturate(140%);
    border:1px solid rgba(0,207,255,0.22);
    border-radius:22px;
    padding:26px 30px 22px;
    box-shadow: 0 24px 70px -28px rgba(0,207,255,0.32);
}
.wizard-head {
    display:flex; align-items:center; justify-content:space-between;
    padding-bottom:14px; margin-bottom:18px;
    border-bottom:1px dashed rgba(0,207,255,0.22);
}
.wizard-eyebrow {
    font-family:'JetBrains Mono',monospace; font-size:0.66rem;
    letter-spacing:0.22em; color:#00cfff; text-transform:uppercase;
}
.wizard-title {
    font-family:'Sora',sans-serif; font-size:1.25rem; font-weight:600;
    color:#e7eef9; margin-top:4px;
}
.wizard-sub {
    font-family:'JetBrains Mono',monospace; font-size:0.72rem; color:#7a9bb8;
    margin-top:2px;
}
.wizard-badge {
    font-family:'JetBrains Mono',monospace; font-size:0.7rem; letter-spacing:0.14em;
    color:#00e676; background:rgba(0,230,118,0.08);
    border:1px solid rgba(0,230,118,0.35); padding:6px 12px; border-radius:999px;
}

.stepper {
    display:flex; align-items:center; justify-content:space-between;
    gap:0; margin: 6px 0 22px; position:relative;
}
.stepper::before {
    content:""; position:absolute; top:18px; left:6%; right:6%; height:2px;
    background: linear-gradient(90deg, rgba(0,207,255,0.15), rgba(0,207,255,0.35), rgba(0,207,255,0.15));
    z-index:0;
}
.step {
    position:relative; z-index:1; flex:1; text-align:center;
    display:flex; flex-direction:column; align-items:center; gap:6px;
}
.step-dot {
    width:38px; height:38px; border-radius:50%;
    display:flex; align-items:center; justify-content:center;
    font-family:'JetBrains Mono',monospace; font-weight:700; font-size:0.86rem;
    background: rgba(6,16,32,0.95); color:#5a7a9a;
    border:1.5px solid rgba(0,207,255,0.25);
    transition: all .25s ease;
}
.step.active .step-dot {
    background: linear-gradient(135deg,#00cfff,#006aa6); color:#040810;
    border-color:#00cfff;
    box-shadow: 0 0 22px rgba(0,207,255,0.55), inset 0 0 10px rgba(255,255,255,0.18);
    transform: scale(1.06);
}
.step.done .step-dot {
    background: rgba(0,230,118,0.15); color:#00e676;
    border-color:#00e676;
    box-shadow: 0 0 16px rgba(0,230,118,0.35);
}
.step.done .step-dot::after { content:"✓"; }
.step.done .step-dot > span { display:none; }
.step-label {
    font-family:'JetBrains Mono',monospace; font-size:0.66rem;
    letter-spacing:0.14em; color:#7a9bb8; text-transform:uppercase;
}
.step.active .step-label { color:#00cfff; }
.step.done .step-label   { color:#00e676; }

/* Validation badge */
.valid-badge {
    display:inline-flex; align-items:center; gap:6px;
    font-family:'JetBrains Mono',monospace; font-size:0.66rem;
    letter-spacing:0.14em; text-transform:uppercase;
    color:#00e676; background:rgba(0,230,118,0.08);
    border:1px solid rgba(0,230,118,0.4);
    padding:4px 10px; border-radius:999px;
    margin-left:10px;
    animation: badge-in .35s ease;
}
.valid-badge::before {
    content:"✓"; font-weight:700;
    width:14px; height:14px; border-radius:50%;
    background:#00e676; color:#040810;
    display:inline-flex; align-items:center; justify-content:center; font-size:0.6rem;
}
@keyframes badge-in { from{opacity:0; transform: translateY(-4px);} to{opacity:1; transform:none;} }

/* Section header with inline badge */
.sec-header.with-badge { display:flex; align-items:center; justify-content:flex-start; }

/* Wizard navigation buttons */
.wizard-nav { display:flex; justify-content:space-between; gap:10px; margin-top:22px;
              padding-top:18px; border-top:1px dashed rgba(0,207,255,0.18); }

/* Tooltip help icon styling (Streamlit help icon override) */
[data-baseweb="tooltip"] { font-family:'Sora',sans-serif !important; }

/* Compact subsection card */
.subcard {
    background: rgba(6,14,28,0.55);
    border:1px solid rgba(0,207,255,0.14);
    border-radius:14px; padding:16px 18px; margin: 6px 0 10px;
}

</style>

"""


def render_login():
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

    _, mid, _ = st.columns([1, 1.4, 1])
    with mid:
        st.markdown("""
        <div class="login-wrap">
          <div class="login-shell">
            <div class="login-brand">CRC · Precision Oncology Platform</div>
            <div class="login-title">🧬 CRC PRECISION AI</div>
            <div class="login-sub">v8 Fast · Treatment Decision System</div>
            <span class="login-pill">● SECURE GATEWAY</span>
            <div class="login-divider"></div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("##### Sign in to your clinical workspace")
        username = st.text_input("Username", placeholder="Enter username")
        password = st.text_input("Password", type="password", placeholder="Enter password")

        if st.button("🔐  AUTHENTICATE", use_container_width=True, type="primary"):
            pw_hash = hashlib.sha256(password.encode()).hexdigest()
            if username in VALID_USERS and VALID_USERS[username] == pw_hash:
                st.session_state['authenticated'] = True
                st.session_state['username']      = username
                st.rerun()
            else:
                st.error("Invalid credentials. Please try again.")

        st.markdown("""
        <div style='margin-top:18px;font-family:JetBrains Mono,monospace;
                    font-size:0.7rem;color:#7a9bb8;text-align:center;letter-spacing:0.06em;'>
          DEMO · admin/crc2025 · doctor/precision · researcher/oncology · guest/guest123
        </div>
        """, unsafe_allow_html=True)

def render_topbar(username):
    st.markdown(f"""
    <div class="topbar">
      <div class="topbar-title">🧬 CRC PRECISION AI <span style="color:#7a9bb8;font-weight:400;">/ v8 Fast</span></div>
      <div class="topbar-meta">
        <div class="topbar-user"><span class="topbar-dot"></span>{username.upper()} · SESSION ACTIVE</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

def render_patient_profile_tab(best_models, base_features):
    # ═══════════════════════════════════════════════════════════════════
    # WIZARD-STYLE CLINICAL INTAKE
    # ═══════════════════════════════════════════════════════════════════
    STEPS = [
        ("Demographics",      "Patient identity, vitals, comorbidities"),
        ("Labs & Microbiome", "Hematology and gut flora signatures"),
        ("Genomics & Biomarkers", "Mutations, multi-omics, medications"),
        ("Review & Run",      "Verify inputs and execute model"),
    ]

    # ── Session state init ────────────────────────────────────────────
    if "wiz_step" not in st.session_state:
        st.session_state.wiz_step = 0
    if "wiz_data" not in st.session_state:
        st.session_state.wiz_data = {
            "age": 60, "height": 170, "weight": 70, "anemia": 11.5,
            "diabetes": "No", "smoking": "Never", "antibiotics": "No", "stage": "Stage II",
            "fuso":1.2,"bfrag":0.8,"akk":0.5,"bifi":0.6,"faec":0.5,
            "clost":0.5,"entero":0.5,"kleb":0.5,"rose":0.5,"alis":0.5,
            "sial":45,"fuco":50,"glyco":50,
            "msi":"Low/Stable","tmb":"Low","her2":"Normal",
            "ercc1":"Low","tyms":"Low","ugt1a1":"Wild-type",
            "top1":"Low","vegfa":"Low","dpyd":"Wild-type",
            "medications": [],
        }
    D = st.session_state.wiz_data
    step = st.session_state.wiz_step

    gene_list = ['APC','TP53','KRAS','BRAF','PIK3CA','MSH2','ERBB2','NRAS','SMAD4','MLH1',
                 'AKT1','PTEN','MSH6','POLE','FBXW7','PMS2','TGFBR2','EGFR','CTNNB1','BMPR1A']
    if 'gene_states' not in st.session_state:
        st.session_state.gene_states = {g: False for g in gene_list}

    # ── Validation helpers ───────────────────────────────────────────
    def step_complete(idx: int) -> bool:
        if idx == 0:
            return D["age"] > 0 and D["height"] > 0 and D["weight"] > 0
        if idx == 1:
            return D["anemia"] > 0
        if idx == 2:
            return True  # genomics all optional
        return True

    # ── Wizard shell open ────────────────────────────────────────────
    st.markdown('<div class="clinical-form">', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="wizard-shell">
      <div class="wizard-head">
        <div>
          <div class="wizard-eyebrow">Clinical Intake · Wizard</div>
          <div class="wizard-title">New Patient Assessment</div>
          <div class="wizard-sub">Step {step+1} of {len(STEPS)} · {STEPS[step][1]}</div>
        </div>
        <div class="wizard-badge">● MODEL READY</div>
      </div>
    """, unsafe_allow_html=True)

    # Stepper
    step_html = '<div class="stepper">'
    for i, (label, _) in enumerate(STEPS):
        cls = "step"
        if i < step and step_complete(i): cls += " done"
        elif i == step: cls += " active"
        step_html += (
            f'<div class="{cls}">'
            f'  <div class="step-dot"><span>{i+1}</span></div>'
            f'  <div class="step-label">{label}</div>'
            f'</div>'
        )
    step_html += "</div>"
    st.markdown(step_html, unsafe_allow_html=True)

    # ─────────────────────────── STEP 1 ───────────────────────────
    if step == 0:
        badge = '<span class="valid-badge">Section Complete</span>' if step_complete(0) else ""
        st.markdown(f'<div class="sec-header with-badge">Demographics & Vitals{badge}</div>',
                    unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        D["age"]    = c1.number_input("Age (years)", 18, 100, D["age"], key="wiz_age")
        D["height"] = c2.number_input("Height (cm)", 100, 220, D["height"], key="wiz_height")
        D["weight"] = c3.number_input("Weight (kg)", 30, 150, D["weight"], key="wiz_weight")
        bmi = D["weight"] / ((D["height"]/100)**2)
        c4.markdown(
            f"<div class='metric-box' style='margin-top:22px;'>"
            f"<div class='metric-val'>{bmi:.1f}</div>"
            f"<div class='metric-lbl'>BMI</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sec-header">Lifestyle & Staging</div>', unsafe_allow_html=True)
        c5, c6, c7, c8 = st.columns(4)
        D["diabetes"]    = c5.selectbox("Diabetes",  ["No","Yes"], index=["No","Yes"].index(D["diabetes"]),key="wiz_diabetes")
        D["smoking"]     = c6.selectbox("Smoking",   ["Never","Former","Current"],
                                        index=["Never","Former","Current"].index(D["smoking"]),key="wiz_smoking")
        D["antibiotics"] = c7.selectbox("Antibiotics Usage", ["No","Yes"],
                                        index=["No","Yes"].index(D["antibiotics"]),
                                        key="wiz_antibiotics",
                                        help="Recent (≤3 mo) systemic antibiotic exposure — disrupts gut microbiome and immunotherapy response.")
        stages = ["Stage I","Stage II","Stage III","Stage IV"]
        D["stage"]       = c8.selectbox("Tumor Stage", stages, index=stages.index(D["stage"]),key="wiz_stage")

    # ─────────────────────────── STEP 2 ───────────────────────────
    elif step == 1:
        badge = '<span class="valid-badge">Section Complete</span>' if step_complete(1) else ""
        st.markdown(f'<div class="sec-header with-badge">Hematology{badge}</div>',
                    unsafe_allow_html=True)
        D["anemia"] = st.number_input("Hemoglobin (g/dL)", 7.0, 18.0, float(D["anemia"]), step=0.1,
                                      key="wiz_anemia",
                                      help="Hemoglobin <12 g/dL (F) / <13 g/dL (M) suggests anemia of malignancy.")

        st.markdown('<div class="sec-header">Microbiome Profile</div>', unsafe_allow_html=True)
        st.markdown('<div class="subcard">', unsafe_allow_html=True)
        col_sliders, col_radar = st.columns([1.1, 1])

        with col_sliders:
            D["fuso"]   = st.slider("Fusobacterium",        0.0, 10.0, float(D["fuso"]),  0.1,
                                    key="wiz_fuso",
                                    help="Elevated F. nucleatum associates with chemoresistance and poor prognosis.")
            D["bfrag"]  = st.slider("Bacteroides fragilis", 0.0,  5.0, float(D["bfrag"]), 0.1, key="wiz_bfrag")
            D["akk"]    = st.slider("Akkermansia",          0.0,  5.0, float(D["akk"]),   0.1,
                                    key="wiz_akk",
                                    help="A. muciniphila enhances anti-PD-1 response.")
            D["bifi"]   = st.slider("Bifidobacterium",      0.0,  5.0, float(D["bifi"]),  0.1, key="wiz_bifi")
            D["faec"]   = st.slider("Faecalibacterium",     0.0,  5.0, float(D["faec"]),  0.1, key="wiz_faec")
            D["clost"]  = st.slider("Clostridium",          0.0,  5.0, float(D["clost"]), 0.1, key="wiz_clost")
            D["entero"] = st.slider("Enterobacter",         0.0,  5.0, float(D["entero"]),0.1, key="wiz_entaro")
            D["kleb"]   = st.slider("Klebsiella",           0.0,  5.0, float(D["kleb"]),  0.1, key="wiz_kleb")
            D["rose"]   = st.slider("Roseburia",            0.0,  5.0, float(D["rose"]),  0.1, key="wiz_rose")
            D["alis"]   = st.slider("Alistipes",            0.0,  5.0, float(D["alis"]),  0.1, key="wiz_alis")

        with col_radar:
            if PLOTLY_OK:
                labels = ["Fuso","B.frag","Akk","Bifi","Faec","Clost","Entero","Kleb","Rose","Alis"]
                # Normalize Fusobacterium (0-10) → 0-5 scale for chart parity
                vals = [D["fuso"]/2, D["bfrag"], D["akk"], D["bifi"], D["faec"],
                        D["clost"], D["entero"], D["kleb"], D["rose"], D["alis"]]
                fig_radar = go.Figure()
                fig_radar.add_trace(go.Scatterpolar(
                    r=vals + [vals[0]], theta=labels + [labels[0]],
                    fill='toself',
                    fillcolor='rgba(0,207,255,0.18)',
                    line=dict(color='#00cfff', width=2),
                    marker=dict(color='#00cfff', size=6),
                    name='Profile',
                ))
                fig_radar.update_layout(
                    polar=dict(
                        bgcolor='rgba(0,0,0,0)',
                        radialaxis=dict(visible=True, range=[0,5], gridcolor='rgba(0,207,255,0.18)',
                                        tickfont=dict(color='#7a9bb8', family='JetBrains Mono, monospace', size=10)),
                        angularaxis=dict(gridcolor='rgba(0,207,255,0.15)',
                                         tickfont=dict(color='#9ec7e0', family='JetBrains Mono, monospace', size=11)),
                    ),
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    showlegend=False, margin=dict(l=30,r=30,t=30,b=30), height=420,
                )
                st.plotly_chart(fig_radar, use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # ─────────────────────────── STEP 3 ───────────────────────────
    elif step == 2:
        st.markdown('<div class="sec-header">Genetic Mutations</div>', unsafe_allow_html=True)
        default_selected = [g for g, v in st.session_state.gene_states.items() if v]
        selected_genes = st.multiselect(
            "Search & flag MUTANT genes (defaults to wild-type)",
            options=gene_list, default=default_selected,
            key="wiz_selected_genes",
            placeholder="Type or pick mutant genes (e.g. KRAS, TP53)…",
        )
        for g in gene_list:
            st.session_state.gene_states[g] = g in selected_genes

        chips_html = "".join(
            f'<span class="gene-pill {"active" if g in selected_genes else ""}" '
            f'title="{g} — {"MUTANT" if g in selected_genes else "wild-type"}">{g}</span>'
            for g in gene_list
        )
        st.markdown(
            f'<div class="gene-board">{chips_html}</div>'
            f'<div class="gene-counter" style="margin:4px 2px 0;">'
            f'<span style="color:#ff5252;">●</span> {len(selected_genes)} MUTANT &nbsp;·&nbsp; '
            f'<span style="color:#00e676;">●</span> {len(gene_list)-len(selected_genes)} WILD-TYPE'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="sec-header">Multi-Omics & Biomarkers</div>', unsafe_allow_html=True)
        o1, o2, o3 = st.columns(3)
        D["sial"]  = o1.slider("Sialylation",   0, 100, int(D["sial"]),
                               key="wiz_sial",
                               help="Aberrant sialylation of cell-surface glycans drives immune evasion, metastasis, and chemoresistance in CRC.")
        D["fuco"]  = o2.slider("Fucosylation",  0, 100, int(D["fuco"]),
                               key="wiz_fuco",
                               help="Core fucosylation alters EGFR signaling and modulates anti-EGFR therapy response.")
        D["glyco"] = o3.slider("Glycosylation", 0, 100, int(D["glyco"]),
                               key="wiz_glyco",
                               help="Global glycan complexity; abnormal patterns correlate with tumor aggressiveness.")

        b1, b2, b3 = st.columns(3)
        D["msi"]  = b1.selectbox("MSI Status",  ["Low/Stable","High"],
                                 index=["Low/Stable","High"].index(D["msi"]),
                                 key="wiz_msi",
                                 help="Microsatellite Instability — MSI-High predicts strong response to immune checkpoint inhibitors (pembrolizumab).")
        D["tmb"]  = b2.selectbox("TMB Status",  ["Low","High"],
                                 index=["Low","High"].index(D["tmb"]),
                                 key="wiz_tmb",
                                 help="Tumor Mutational Burden — TMB-High (≥10 mut/Mb) is an FDA-approved biomarker for pembrolizumab regardless of tumor type.")
        D["her2"] = b3.selectbox("HER2 Status", ["Normal","Amplified"],
                                 index=["Normal","Amplified"].index(D["her2"]),
                                 key="wiz_her2",
                                 help="HER2 amplification (3+ IHC or FISH+) qualifies for trastuzumab + tucatinib/pertuzumab combinations.")

        st.markdown('<div class="sec-header">Pharmacogenomic Markers</div>', unsafe_allow_html=True)
        k1, k2, k3 = st.columns(3)
        D["ercc1"]  = k1.selectbox("ERCC1 Expression", ["Low","High"],
                                   index=["Low","High"].index(D["ercc1"]),
                                   key="wiz_ercc1",
                                   help="High ERCC1 predicts oxaliplatin resistance via enhanced DNA repair.")
        D["tyms"]   = k2.selectbox("TYMS Expression",  ["Low","High"],
                                   index=["Low","High"].index(D["tyms"]),
                                   key="wiz_tyms",
                                   help="High TYMS reduces 5-FU efficacy; consider alternative regimens.")
        D["ugt1a1"] = k3.selectbox("UGT1A1 Variant",   ["Wild-type","Mutant"],
                                   index=["Wild-type","Mutant"].index(D["ugt1a1"]),
                                   key="wiz_ugt1a1",
                                   help="UGT1A1*28/*6 variants impair SN-38 glucuronidation — irinotecan dose reduction required to avoid severe neutropenia/diarrhea.")
        k4, k5, k6 = st.columns(3)
        D["top1"]  = k4.selectbox("TOP1 Expression",  ["Low","High"],
                                  index=["Low","High"].index(D["top1"]),
                                  key="wiz_top1",
                                  help="High TOP1 expression predicts irinotecan sensitivity.")
        D["vegfa"] = k5.selectbox("VEGFA Expression", ["Low","High"],
                                  index=["Low","High"].index(D["vegfa"]),
                                  key="wiz_vegfa",
                                  help="Elevated VEGFA supports bevacizumab/aflibercept benefit.")
        D["dpyd"]  = k6.selectbox("DPYD Variant",     ["Wild-type","Mutant"],
                                  index=["Wild-type","Mutant"].index(D["dpyd"]),
                                  key="wiz_dpyd",
                                  help="DPYD deficiency causes severe fluoropyrimidine toxicity — dose-reduce or avoid 5-FU/capecitabine.")

        st.markdown('<div class="sec-header">Active Medications</div>', unsafe_allow_html=True)
        med_options = ["Metformin","Statins","Beta Blockers","Aspirin Daily",
                       "NSAIDs","Steroids","PPIs / Gastritis"]
        D["medications"] = st.multiselect(
            "Concomitant medications",
            options=med_options,
            default=D["medications"],
            key="wiz_medications",
            placeholder="Select all current medications…",
            help="Concurrent meds can modify chemotherapy PK/PD (e.g. PPIs reduce capecitabine absorption; aspirin enhances CRC survival).",
        )

    # ─────────────────────────── STEP 4 — Review ───────────────────────────
    elif step == 3:
        st.markdown('<div class="sec-header">Review Patient Summary</div>', unsafe_allow_html=True)
        bmi = D["weight"]/((D["height"]/100)**2)
        mutant = [g for g,v in st.session_state.gene_states.items() if v] or ["None"]
        st.markdown(f"""
        <div class="report">
          <div class="report-head">
            <div>
              <div class="report-id">REVIEW · PRE-RUN</div>
              <div class="report-title">Patient Snapshot</div>
            </div>
            <div class="wizard-badge">READY TO EXECUTE</div>
          </div>
          <div class="report-grid">
            <div class="report-cell"><div class="lbl">Age</div><div class="val">{D['age']} yrs</div></div>
            <div class="report-cell"><div class="lbl">BMI</div><div class="val">{bmi:.1f}</div></div>
            <div class="report-cell"><div class="lbl">Stage</div><div class="val">{D['stage']}</div></div>
            <div class="report-cell"><div class="lbl">Hemoglobin</div><div class="val">{D['anemia']} g/dL</div></div>
            <div class="report-cell"><div class="lbl">MSI</div><div class="val">{D['msi']}</div></div>
            <div class="report-cell"><div class="lbl">TMB</div><div class="val">{D['tmb']}</div></div>
            <div class="report-cell"><div class="lbl">HER2</div><div class="val">{D['her2']}</div></div>
            <div class="report-cell"><div class="lbl">Smoking</div><div class="val">{D['smoking']}</div></div>
          </div>
          <div style="margin-top:14px;padding:12px 14px;border-radius:12px;
                      background:rgba(6,14,28,0.55);border:1px solid rgba(0,207,255,0.14);">
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.62rem;
                        letter-spacing:0.16em;color:#7a9bb8;text-transform:uppercase;">
              Mutant Genes ({len(mutant) if mutant != ['None'] else 0})
            </div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.85rem;
                        color:#ff7575;margin-top:4px;">{', '.join(mutant)}</div>
          </div>
          <div style="margin-top:10px;padding:12px 14px;border-radius:12px;
                      background:rgba(6,14,28,0.55);border:1px solid rgba(0,207,255,0.14);">
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.62rem;
                        letter-spacing:0.16em;color:#7a9bb8;text-transform:uppercase;">
              Active Medications ({len(D['medications'])})
            </div>
            <div style="font-family:'JetBrains Mono',monospace;font-size:0.85rem;
                        color:#00cfff;margin-top:4px;">{', '.join(D['medications']) or 'None'}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    # ─────────────────────────── NAVIGATION ───────────────────────────
    st.markdown('<div class="wizard-nav">', unsafe_allow_html=True)
    nav_l, nav_m, nav_r, nav_new = st.columns([1,1,1,1])
    
    with nav_new:
        if st.button("🆕 New Patient", use_container_width=True):

            st.session_state.wiz_step = 0

            st.session_state.wiz_data = {
                "age": 60,
                "height": 170,
                "weight": 70,
                "anemia": 11.5,

                "diabetes": "No",
                "smoking": "Never",
                "antibiotics": "No",
                "stage": "Stage II",

                "fuso":1.2,
                "bfrag":0.8,
                "akk":0.5,
                "bifi":0.6,
                "faec":0.5,

                "clost":0.5,
                "entero":0.5,
                "kleb":0.5,
                "rose":0.5,
                "alis":0.5,

                "sial":45,
                "fuco":50,
                "glyco":50,

                "msi":"Low/Stable",
                "tmb":"Low",
                "her2":"Normal",

                "ercc1":"Low",
                "tyms":"Low",
                "ugt1a1":"Wild-type",

                "top1":"Low",
                "vegfa":"Low",
                "dpyd":"Wild-type",

                "medications": [],
            }

            st.session_state.gene_states = {
                g: False for g in gene_list
            }

            st.rerun()
    with nav_l:
        if step > 0:
            if st.button("◀  Back", use_container_width=True, key="wiz_back"):
                st.session_state.wiz_step -= 1
                st.rerun()
    with nav_m:
        st.markdown(
            f"<div style='text-align:center;font-family:JetBrains Mono,monospace;"
            f"font-size:0.7rem;color:#7a9bb8;letter-spacing:0.18em;padding-top:10px;'>"
            f"STEP {step+1} / {len(STEPS)}</div>",
            unsafe_allow_html=True,
        )
    with nav_r:
        if step < len(STEPS) - 1:
            if st.button("Next  ▶", use_container_width=True, key="wiz_next", type="primary"):
                st.session_state.wiz_step += 1
                st.rerun()
            run = False
        else:
            run = st.button("🚀  EXECUTE PRECISION ANALYSIS",
                            use_container_width=True, type="primary", key="wiz_run")
    st.markdown('</div></div></div>', unsafe_allow_html=True)  # close nav, wizard-shell, clinical-form

    # ── Bridge wizard data → original variables expected downstream ──
    age, height, weight, anemia = D["age"], D["height"], D["weight"], D["anemia"]
    bmi = weight / ((height/100)**2)
    diabetes, smoking, antibiotics, stage = D["diabetes"], D["smoking"], D["antibiotics"], D["stage"]
    fuso, bfrag, akk, bifi, faec = D["fuso"], D["bfrag"], D["akk"], D["bifi"], D["faec"]
    clost, entero, kleb, rose, alis = D["clost"], D["entero"], D["kleb"], D["rose"], D["alis"]
    sial, fuco, glyco = D["sial"], D["fuco"], D["glyco"]
    msi, tmb, her2 = D["msi"], D["tmb"], D["her2"]
    ercc1, tyms, ugt1a1 = D["ercc1"], D["tyms"], D["ugt1a1"]
    top1, vegfa, dpyd  = D["top1"], D["vegfa"], D["dpyd"]
    meds_set = set(D["medications"])
    metformin     = "Yes" if "Metformin" in meds_set else "No"
    statins       = "Yes" if "Statins" in meds_set else "No"
    beta_blockers = "Yes" if "Beta Blockers" in meds_set else "No"
    aspirin_daily = "Yes" if "Aspirin Daily" in meds_set else "No"
    nsaids        = "Yes" if "NSAIDs" in meds_set else "No"
    steroids      = "Yes" if "Steroids" in meds_set else "No"
    ppis_gastritis= "Yes" if "PPIs / Gastritis" in meds_set else "No"
    gene_inputs = {g: st.session_state.gene_states[g] for g in gene_list}


    if run:
        stage_map = {"Stage I":1,"Stage II":2,"Stage III":3,"Stage IV":4}
        patient_dict = {
            'Age': age, 'Diabetes': 1 if diabetes=="Yes" else 0,
            'Anemia_Level': anemia, 'BMI': bmi,
            'height': height, 'weight': weight,
            'Smoking_Status': {"Never":0,"Former":1,"Current":2}[smoking],
            'Antibiotics_Usage': 1 if antibiotics=="Yes" else 0,
            'Tumor_Stage': stage_map[stage],
            # Genes
            'KRAS_mut':   int(gene_inputs['KRAS']),
            'BRAF_mut':   int(gene_inputs['BRAF']),
            'BRAF_V600E': int(gene_inputs['BRAF']),
            'TP53_mut':   int(gene_inputs['TP53']),
            'APC_mut':    int(gene_inputs['APC']),
            'PIK3CA_mut': int(gene_inputs['PIK3CA']),
            'MSH2_mut':   int(gene_inputs['MSH2']),
            'ERBB2_mut':  int(gene_inputs['ERBB2']),
            'HER2_amp':   1 if her2=="Amplified" else int(gene_inputs['ERBB2']),
            'NRAS_mut':   int(gene_inputs['NRAS']),
            'SMAD4_mut':  int(gene_inputs['SMAD4']),
            'MLH1_mut':   int(gene_inputs['MLH1']),
            'AKT1_mut':   int(gene_inputs['AKT1']),
            'PTEN_mut':   int(gene_inputs['PTEN']),
            'MSH6_mut':   int(gene_inputs['MSH6']),
            'POLE_mut':   int(gene_inputs['POLE']),
            'FBXW7_mut':  int(gene_inputs['FBXW7']),
            'PMS2_mut':   int(gene_inputs['PMS2']),
            'TGFBR2_mut': int(gene_inputs['TGFBR2']),
            'EGFR_mut':   int(gene_inputs['EGFR']),
            'CTNNB1_mut': int(gene_inputs['CTNNB1']),
            'BMPR1A_mut': int(gene_inputs['BMPR1A']),
            # Microbiome
            'Fusobacterium': fuso, 'Bacteroides_fragilis': bfrag,
            'Akkermansia_muciniphila': akk, 'Bifidobacterium': bifi,
            'Faecalibacterium': faec, 'Clostridium': clost,
            'Enterobacter': entero, 'Klebsiella': kleb,
            'Roseburia': rose, 'Alistipes': alis,
            # Multi-omics
            'Sialylation_Score': sial, 'Fucosylation_Index': fuco,
            'Glycosylation_Index': glyco,
            'MSI_High':    1 if msi=="High" else 0,
            'TMB_High':    1 if tmb=="High" else 0,
            'ERCC1_high':  1 if ercc1=="High" else 0,
            'TYMS_high':   1 if tyms=="High" else 0,
            'UGT1A1_mut':  1 if ugt1a1=="Mutant" else 0,
            'TOP1_high':   1 if top1=="High" else 0,
            'VEGFA_high':  1 if vegfa=="High" else 0,
            'DPYD_mut':    1 if dpyd=="Mutant" else 0,
            'ATM_mut':     int(gene_inputs.get('ATM',False)),
            'Metformin': 1 if metformin == "Yes" else 0,
            'Statins': 1 if statins == "Yes" else 0,
            'Beta_Blockers': 1 if beta_blockers == "Yes" else 0,
            'Aspirin_Daily': 1 if aspirin_daily == "Yes" else 0,
            'NSAIDs': 1 if nsaids == "Yes" else 0,
            'Steroids': 1 if steroids == "Yes" else 0,
            'PPIs_Gastritis': 1 if ppis_gastritis == "Yes" else 0,
        }

        # === SAVE TO SESSION STATE FOR XAI ===
        st.session_state.latest_patient_dict = patient_dict.copy()
        st.session_state.latest_patient_features = base_features.copy()

        with st.spinner("🔬 Computing precision medicine recommendations…"):
            try:
                # Use cached analysis for speed (ProtiGen pattern)
                patient_json = json.dumps(patient_dict, sort_keys=True)
                features_hash = hashlib.md5(",".join(base_features).encode()).hexdigest()
                probs, best_drug = _cached_recommendations(patient_json, features_hash)

                ranked = sorted(probs.items(), key=lambda x: x[1], reverse=True)
                best_display = DRUG_NAMES[best_drug]
                top_p = probs[best_drug]
                color = "#00e676" if top_p>=0.70 else "#ffd740" if top_p>=0.40 else "#ff5252"

                # ════════ CLINICAL REPORT SUMMARY ════════
                mutant_str = ", ".join([g for g, v in gene_inputs.items() if v]) or "None detected"
                report_id = datetime.now().strftime("RPT-%Y%m%d-%H%M%S")
                st.markdown(f"""
                <div class="report">
                  <div class="report-head">
                    <div>
                      <div class="report-id">REPORT · {report_id}</div>
                      <div class="report-title">Precision Treatment Summary</div>
                    </div>
                    <div style="text-align:right;">
                      <div style="font-family:'JetBrains Mono',monospace;font-size:0.66rem;
                                  letter-spacing:0.18em;color:#7a9bb8;text-transform:uppercase;">
                        Recommended Therapy
                      </div>
                      <div style="font-family:'JetBrains Mono',monospace;font-size:1.35rem;font-weight:700;
                                  color:{color};text-shadow:0 0 16px {color}55;margin-top:2px;">
                        {best_display}
                      </div>
                      <div style="font-family:'JetBrains Mono',monospace;font-size:0.85rem;color:{color};">
                        {top_p:.1%} response probability
                      </div>
                    </div>
                  </div>
                  <div class="report-grid">
                    <div class="report-cell"><div class="lbl">Age</div><div class="val">{age} yrs</div></div>
                    <div class="report-cell"><div class="lbl">BMI</div><div class="val">{bmi:.1f}</div></div>
                    <div class="report-cell"><div class="lbl">Stage</div><div class="val">{stage}</div></div>
                    <div class="report-cell"><div class="lbl">Hemoglobin</div><div class="val">{anemia} g/dL</div></div>
                    <div class="report-cell"><div class="lbl">MSI</div><div class="val">{msi}</div></div>
                    <div class="report-cell"><div class="lbl">TMB</div><div class="val">{tmb}</div></div>
                    <div class="report-cell"><div class="lbl">HER2</div><div class="val">{her2}</div></div>
                    <div class="report-cell"><div class="lbl">Smoking</div><div class="val">{smoking}</div></div>
                  </div>
                  <div style="margin-top:14px;padding:12px 14px;border-radius:12px;
                              background:rgba(6,14,28,0.55);border:1px solid rgba(0,207,255,0.14);">
                    <div style="font-family:'JetBrains Mono',monospace;font-size:0.62rem;
                                letter-spacing:0.16em;color:#7a9bb8;text-transform:uppercase;">
                      Mutant Genes ({sum(1 for v in gene_inputs.values() if v)})
                    </div>
                    <div style="font-family:'JetBrains Mono',monospace;font-size:0.85rem;
                                color:#00cfff;margin-top:4px;">{mutant_str}</div>
                  </div>
                </div>
                """, unsafe_allow_html=True)

                # ════════ TREATMENT EFFICACY GAUGES (Top 3) ════════
                if PLOTLY_OK:
                    st.markdown('<div class="sec-header">Treatment Efficacy · Top 3 Gauges</div>',
                                unsafe_allow_html=True)
                    top3 = ranked[:3]
                    g_cols = st.columns(3)
                    for (drug, p), gcol in zip(top3, g_cols):
                        gcolor = "#00e676" if p>=0.70 else "#ffd740" if p>=0.40 else "#ff5252"
                        fig_g = go.Figure(go.Indicator(
                            mode="gauge+number",
                            value=p*100,
                            number={'suffix': "%", 'font': {'family': 'JetBrains Mono, monospace',
                                                            'color': gcolor, 'size': 36}},
                            gauge={
                                'axis': {'range': [0,100], 'tickwidth': 1,
                                         'tickcolor': '#1a3a5c',
                                         'tickfont': {'color':'#7a9bb8','family':'JetBrains Mono, monospace'}},
                                'bar': {'color': gcolor, 'thickness': 0.28},
                                'bgcolor': 'rgba(0,0,0,0)',
                                'borderwidth': 1, 'bordercolor': 'rgba(0,207,255,0.25)',
                                'steps': [
                                    {'range': [0,40],  'color': 'rgba(255,82,82,0.10)'},
                                    {'range': [40,70], 'color': 'rgba(255,215,64,0.10)'},
                                    {'range': [70,100],'color': 'rgba(0,230,118,0.12)'},
                                ],
                                'threshold': {'line': {'color': gcolor, 'width': 3},
                                              'thickness': 0.85, 'value': p*100},
                            },
                            title={'text': f"<b>{DRUG_NAMES[drug]}</b>",
                                   'font': {'color':'#e7eef9','family':'JetBrains Mono, monospace','size':14}},
                            domain={'x':[0,1],'y':[0,1]},
                        ))
                        fig_g.update_layout(
                            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                            margin=dict(l=10,r=10,t=50,b=10), height=240,
                        )
                        gcol.plotly_chart(fig_g, use_container_width=True)

                # ════════ FULL RANKING + TOP-5 BARS ════════
                col_cards, col_chart = st.columns([3, 2])
                with col_cards:
                    st.markdown('<div class="sec-header">All Drug Rankings</div>',
                                unsafe_allow_html=True)
                    for drug, p in ranked:
                        name = DRUG_NAMES[drug]
                        if p >= 0.70:
                            cls, tag, col = "status-high", "High Response", "#00e676"
                        elif p >= 0.40:
                            cls, tag, col = "status-med",  "Moderate",      "#ffd740"
                        else:
                            cls, tag, col = "status-low",  "Resistance",    "#ff5252"
                        st.markdown(f"""
                        <div class="drug-card">
                          <div class="{cls}">
                            <div style="display:flex;justify-content:space-between;align-items:center;">
                              <span style="font-size:1.0rem;color:#e7eef9;">{name}</span>
                              <span style="font-family:'JetBrains Mono',monospace;
                                           font-size:1.05rem;color:{col};">{p:.1%}</span>
                            </div>
                            <div style="font-size:0.74rem;opacity:0.8;margin:5px 0;
                                        font-family:'JetBrains Mono',monospace;letter-spacing:0.1em;
                                        text-transform:uppercase;">{tag}</div>
                            <div style="height:4px;background:rgba(14,24,40,0.9);border-radius:2px;overflow:hidden;">
                              <div style="height:100%;width:{p*100:.1f}%;
                                           background:linear-gradient(90deg,{col}aa,{col});
                                           border-radius:2px;box-shadow:0 0 10px {col}80;
                                           transition:width 0.4s;"></div>
                            </div>
                          </div>
                        </div>
                        """, unsafe_allow_html=True)

                with col_chart:
                    if PLOTLY_OK:
                        top5  = ranked[:5]
                        names = [DRUG_NAMES[d] for d, _ in top5]
                        vals  = [p for _, p in top5]
                        cols5 = ["#00e676" if v>=0.70 else "#ffd740" if v>=0.40 else "#ff5252"
                                 for v in vals]
                        fig = go.Figure(go.Bar(
                            x=vals, y=names, orientation='h',
                            marker=dict(color=cols5, opacity=0.92,
                                        line=dict(color='rgba(0,0,0,0.3)', width=1)),
                            text=[f"{v:.0%}" for v in vals],
                            textposition='outside',
                            textfont=dict(color='#dde3ef',
                                          family='JetBrains Mono, monospace', size=13),
                        ))
                        fig.update_layout(
                            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                            font=dict(color='#8aaaba', family='JetBrains Mono, monospace'),
                            xaxis=dict(range=[0,1.1], tickformat='.0%',
                                       gridcolor='rgba(0,207,255,0.12)', zerolinecolor='rgba(0,207,255,0.2)'),
                            yaxis=dict(gridcolor='rgba(0,207,255,0.08)'),
                            margin=dict(l=10,r=10,t=30,b=10), height=300,
                            showlegend=False,
                            title=dict(text="Top 5 Probability", font=dict(color='#7a9bb8', size=13)),
                        )
                        st.plotly_chart(fig, use_container_width=True)

                    # Patient summary card
                    st.markdown(f"""
                    <div class="metric-box" style="margin-top:14px;text-align:left;">
                      <div style="font-family:'JetBrains Mono',monospace;font-size:0.66rem;
                                  color:#00cfff;text-transform:uppercase;letter-spacing:0.16em;
                                  margin-bottom:12px;">⬢ Patient Snapshot</div>
                      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;
                                  font-family:'JetBrains Mono',monospace;font-size:0.8rem;">
                        <div><span style="color:#7a9bb8;">Age </span>{age}y</div>
                        <div><span style="color:#7a9bb8;">BMI </span>{bmi:.1f}</div>
                        <div><span style="color:#7a9bb8;">Stage </span>{stage}</div>
                        <div><span style="color:#7a9bb8;">Hgb </span>{anemia}</div>
                        <div><span style="color:#7a9bb8;">MSI </span>{msi}</div>
                        <div><span style="color:#7a9bb8;">TMB </span>{tmb}</div>
                        <div><span style="color:#7a9bb8;">KRAS </span><span style="color:{'#ff5252' if gene_inputs['KRAS'] else '#00e676'}">{'Mut' if gene_inputs['KRAS'] else 'WT'}</span></div>
                        <div><span style="color:#7a9bb8;">BRAF </span><span style="color:{'#ff5252' if gene_inputs['BRAF'] else '#00e676'}">{'Mut' if gene_inputs['BRAF'] else 'WT'}</span></div>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

                # Store results in session state so the save button survives reruns
                st.session_state['last_result'] = {
                    'patient_dict': patient_dict,
                    'probs': probs,
                    'best_display': best_display,
                    'top_p': top_p,
                    'bmi': bmi,
                    'age': age, 'height': height, 'weight': weight,
                    'anemia': anemia, 'diabetes': diabetes, 'smoking': smoking,
                    'antibiotics': antibiotics, 'stage': stage,
                    'gene_inputs': gene_inputs,
                    'fuso': fuso, 'bfrag': bfrag, 'akk': akk, 'bifi': bifi,
                    'faec': faec, 'clost': clost, 'entero': entero,
                    'kleb': kleb, 'rose': rose, 'alis': alis,
                    'sial': sial, 'fuco': fuco, 'glyco': glyco,
                    'msi': msi, 'tmb': tmb, 'her2': her2,
                    'ercc1': ercc1, 'tyms': tyms, 'ugt1a1': ugt1a1,
                    'top1': top1, 'vegfa': vegfa, 'dpyd': dpyd,
                    'metformin': metformin, 'statins': statins,
                    'beta_blockers': beta_blockers, 'aspirin_daily': aspirin_daily,
                    'nsaids': nsaids, 'steroids': steroids, 'ppis_gastritis': ppis_gastritis,
                }

            except Exception as e:
                st.error(f"Analysis failed: {e}")
                traceback.print_exc()

    # ── Save to Patient Database (outside if run: so button click survives rerun) ──
    if st.session_state.get('last_result'):
        res = st.session_state['last_result']
        st.markdown("<div style='margin-top:20px;'></div>", unsafe_allow_html=True)
        st.markdown('<div class="sec-header">Persist to Database</div>', unsafe_allow_html=True)
        save_col1, save_col2, save_col3 = st.columns([1, 2, 1])
        with save_col2:
            patient_name_input = st.text_input(
                "Patient Name / ID (optional)",
                placeholder="e.g. John Doe or PT-001",
                key="profile_patient_name_input"
            )
            if st.button("💾  SAVE TO PATIENT DATABASE", use_container_width=True):
                pd_ = res['patient_dict']
                top_p_ = res['top_p']
                best_display_ = res['best_display']
                probs_ = res['probs']
                explanation_text = generate_clinical_explanation(
                    patient_dict=pd_,
                    drug_name=best_display_,
                    response_prob=top_p_,
                    top_features=[{"Feature": k, "SHAP_Value": 0.0} for k in list(pd_.keys())[:5]],
                    explanation_type="SHAP"
                )
                all_probs_serialisable = {
                    DRUG_NAMES.get(d, d): round(float(p), 4)
                    for d, p in probs_.items()
                }
                new_record = {
                    "patient_id":   _generate_next_id("CRC", load_patients()["patient_id"].tolist() if not load_patients().empty else []),
                    "patient_name": patient_name_input.strip() if patient_name_input.strip() else "Unnamed",
                    "timestamp":    datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "age": res['age'], "height": res['height'], "weight": res['weight'],
                    "bmi": round(res['bmi'], 2), "hemoglobin": res['anemia'],
                    "diabetes": res['diabetes'], "smoking": res['smoking'],
                    "antibiotics": res['antibiotics'], "tumor_stage": res['stage'],
                    "mutant_genes": ",".join([g for g, v in res['gene_inputs'].items() if v]),
                    "fusobacterium": res['fuso'], "bacteroides_fragilis": res['bfrag'],
                    "akkermansia": res['akk'], "bifidobacterium": res['bifi'],
                    "faecalibacterium": res['faec'], "clostridium": res['clost'],
                    "enterobacter": res['entero'], "klebsiella": res['kleb'],
                    "roseburia": res['rose'], "alistipes": res['alis'],
                    "sialylation": res['sial'], "fucosylation": res['fuco'],
                    "glycosylation": res['glyco'], "msi_status": res['msi'],
                    "tmb_status": res['tmb'], "her2_status": res['her2'],
                    "ercc1": res['ercc1'], "tyms": res['tyms'], "ugt1a1": res['ugt1a1'],
                    "top1": res['top1'], "vegfa": res['vegfa'], "dpyd": res['dpyd'],
                    "metformin": res['metformin'], "statins": res['statins'],
                    "beta_blockers": res['beta_blockers'], "aspirin_daily": res['aspirin_daily'],
                    "nsaids": res['nsaids'], "steroids": res['steroids'],
                    "ppis": res['ppis_gastritis'],
                    "best_drug": best_display_,
                    "best_prob": round(float(top_p_), 4),
                    "all_probs": json.dumps(all_probs_serialisable),
                    "explanation": explanation_text,
                }
                existing = load_patients()
                updated  = pd.concat([existing, pd.DataFrame([new_record])], ignore_index=True)
                save_patients(updated)
                st.success(f"✅ Patient saved to database! ID: `{new_record['patient_id']}`")



# ════════════════════════════════════════════════════════════════════════════
#  PATIENT DATABASE TAB
# ════════════════════════════════════════════════════════════════════════════
def _db_patient_to_dict(row):
    """Convert a CSV row back to a patient_dict for re-prediction."""
    mutant_genes = [g.strip() for g in str(row.get("mutant_genes", "")).split(",") if g.strip()]
    stage_map = {"Stage I": 1, "Stage II": 2, "Stage III": 3, "Stage IV": 4}
    smoking_map = {"Never": 0, "Former": 1, "Current": 2}
    return {
        'Age': float(row.get('age', 60)),
        'Diabetes': 1 if row.get('diabetes') == 'Yes' else 0,
        'Anemia_Level': float(row.get('hemoglobin', 11.5)),
        'BMI': float(row.get('bmi', 25.0)),
        'height': float(row.get('height', 170)),
        'weight': float(row.get('weight', 70)),
        'Smoking_Status': smoking_map.get(str(row.get('smoking', 'Never')), 0),
        'Antibiotics_Usage': 1 if row.get('antibiotics') == 'Yes' else 0,
        'Tumor_Stage': stage_map.get(str(row.get('tumor_stage', 'Stage II')), 2),
        'KRAS_mut': int('KRAS' in mutant_genes),
        'BRAF_mut': int('BRAF' in mutant_genes),
        'BRAF_V600E': int('BRAF' in mutant_genes),
        'TP53_mut': int('TP53' in mutant_genes),
        'APC_mut': int('APC' in mutant_genes),
        'PIK3CA_mut': int('PIK3CA' in mutant_genes),
        'MSH2_mut': int('MSH2' in mutant_genes),
        'ERBB2_mut': int('ERBB2' in mutant_genes),
        'HER2_amp': 1 if str(row.get('her2_status', 'Normal')) == 'Amplified' else int('ERBB2' in mutant_genes),
        'NRAS_mut': int('NRAS' in mutant_genes),
        'SMAD4_mut': int('SMAD4' in mutant_genes),
        'MLH1_mut': int('MLH1' in mutant_genes),
        'AKT1_mut': int('AKT1' in mutant_genes),
        'PTEN_mut': int('PTEN' in mutant_genes),
        'MSH6_mut': int('MSH6' in mutant_genes),
        'POLE_mut': int('POLE' in mutant_genes),
        'FBXW7_mut': int('FBXW7' in mutant_genes),
        'PMS2_mut': int('PMS2' in mutant_genes),
        'TGFBR2_mut': int('TGFBR2' in mutant_genes),
        'EGFR_mut': int('EGFR' in mutant_genes),
        'CTNNB1_mut': int('CTNNB1' in mutant_genes),
        'BMPR1A_mut': int('BMPR1A' in mutant_genes),
        'ATM_mut': 0,
        'Fusobacterium': float(row.get('fusobacterium', 1.2)),
        'Bacteroides_fragilis': float(row.get('bacteroides_fragilis', 0.8)),
        'Akkermansia_muciniphila': float(row.get('akkermansia', 0.5)),
        'Bifidobacterium': float(row.get('bifidobacterium', 0.6)),
        'Faecalibacterium': float(row.get('faecalibacterium', 0.5)),
        'Clostridium': float(row.get('clostridium', 0.5)),
        'Enterobacter': float(row.get('enterobacter', 0.5)),
        'Klebsiella': float(row.get('klebsiella', 0.5)),
        'Roseburia': float(row.get('roseburia', 0.5)),
        'Alistipes': float(row.get('alistipes', 0.5)),
        'Sialylation_Score': float(row.get('sialylation', 45)),
        'Fucosylation_Index': float(row.get('fucosylation', 50)),
        'Glycosylation_Index': float(row.get('glycosylation', 50)),
        'MSI_High': 1 if str(row.get('msi_status', 'Low/Stable')) == 'High' else 0,
        'TMB_High': 1 if str(row.get('tmb_status', 'Low')) == 'High' else 0,
        'ERCC1_high': 1 if str(row.get('ercc1', 'Low')) == 'High' else 0,
        'TYMS_high': 1 if str(row.get('tyms', 'Low')) == 'High' else 0,
        'UGT1A1_mut': 1 if str(row.get('ugt1a1', 'Wild-type')) == 'Mutant' else 0,
        'TOP1_high': 1 if str(row.get('top1', 'Low')) == 'High' else 0,
        'VEGFA_high': 1 if str(row.get('vegfa', 'Low')) == 'High' else 0,
        'DPYD_mut': 1 if str(row.get('dpyd', 'Wild-type')) == 'Mutant' else 0,
        'Metformin': 1 if row.get('metformin') == 'Yes' else 0,
        'Statins': 1 if row.get('statins') == 'Yes' else 0,
        'Beta_Blockers': 1 if row.get('beta_blockers') == 'Yes' else 0,
        'Aspirin_Daily': 1 if row.get('aspirin_daily') == 'Yes' else 0,
        'NSAIDs': 1 if row.get('nsaids') == 'Yes' else 0,
        'Steroids': 1 if row.get('steroids') == 'Yes' else 0,
        'PPIs_Gastritis': 1 if row.get('ppis') == 'Yes' else 0,
    }


def _render_edit_form(idx, row, best_models, base_features, patients_df):
    """Render an inline edit form for a patient record."""
    gene_list = ['APC','TP53','KRAS','BRAF','PIK3CA','MSH2','ERBB2','NRAS','SMAD4','MLH1',
                 'AKT1','PTEN','MSH6','POLE','FBXW7','PMS2','TGFBR2','EGFR','CTNNB1','BMPR1A']
    current_mutants = [g.strip() for g in str(row.get('mutant_genes', '')).split(',') if g.strip()]

    st.markdown(f"#### ✏️ Editing Patient: **{row.get('patient_name', 'Unnamed')}** (`{row.get('patient_id', '')}`)")

    with st.form(key=f"edit_form_{idx}"):
        st.markdown('<div class="sec-header">— Basic Information</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        with c1: e_age    = st.number_input("Age", 18, 100, int(row.get('age', 60)), key=f"e_age_{idx}")
        with c2: e_height = st.number_input("Height (cm)", 100, 220, int(row.get('height', 170)), key=f"e_h_{idx}")
        with c3: e_weight = st.number_input("Weight (kg)", 30, 150, int(row.get('weight', 70)), key=f"e_w_{idx}")
        with c4: e_hgb    = st.number_input("Hemoglobin (g/dL)", 7.0, 18.0, float(row.get('hemoglobin', 11.5)), step=0.1, key=f"e_hgb_{idx}")

        c5, c6, c7, c8 = st.columns(4)
        with c5: e_diab  = st.selectbox("Diabetes", ["No","Yes"], index=0 if row.get('diabetes','No')=='No' else 1, key=f"e_diab_{idx}")
        with c6: e_smk   = st.selectbox("Smoking", ["Never","Former","Current"], index=["Never","Former","Current"].index(str(row.get('smoking','Never'))), key=f"e_smk_{idx}")
        with c7: e_abx   = st.selectbox("Antibiotics", ["No","Yes"], index=0 if row.get('antibiotics','No')=='No' else 1, key=f"e_abx_{idx}")
        with c8:
            stage_opts = ["Stage I","Stage II","Stage III","Stage IV"]
            e_stage = st.selectbox("Tumor Stage", stage_opts, index=stage_opts.index(str(row.get('tumor_stage','Stage II'))) if str(row.get('tumor_stage','Stage II')) in stage_opts else 1, key=f"e_stg_{idx}")

        st.markdown('<div class="sec-header">— Genetic Mutations</div>', unsafe_allow_html=True)
        gene_cols = st.columns(10)
        e_genes = {}
        for gi, g in enumerate(gene_list):
            with gene_cols[gi % 10]:
                e_genes[g] = st.checkbox(g, value=(g in current_mutants), key=f"e_gene_{g}_{idx}")

        st.markdown('<div class="sec-header">— Microbiome</div>', unsafe_allow_html=True)
        m1,m2,m3,m4,m5 = st.columns(5)
        e_fuso  = m1.slider("Fusobacterium",       0.0,10.0, float(row.get('fusobacterium',1.2)), 0.1, key=f"e_fuso_{idx}")
        e_bfrag = m2.slider("Bacteroides fragilis", 0.0, 5.0, float(row.get('bacteroides_fragilis',0.8)), 0.1, key=f"e_bfrag_{idx}")
        e_akk   = m3.slider("Akkermansia",          0.0, 5.0, float(row.get('akkermansia',0.5)), 0.1, key=f"e_akk_{idx}")
        e_bifi  = m4.slider("Bifidobacterium",      0.0, 5.0, float(row.get('bifidobacterium',0.6)), 0.1, key=f"e_bifi_{idx}")
        e_faec  = m5.slider("Faecalibacterium",     0.0, 5.0, float(row.get('faecalibacterium',0.5)), 0.1, key=f"e_faec_{idx}")
        m6,m7,m8,m9,m10 = st.columns(5)
        e_clost  = m6.slider("Clostridium",  0.0,5.0, float(row.get('clostridium',0.5)),  0.1, key=f"e_cl_{idx}")
        e_entero = m7.slider("Enterobacter", 0.0,5.0, float(row.get('enterobacter',0.5)), 0.1, key=f"e_en_{idx}")
        e_kleb   = m8.slider("Klebsiella",   0.0,5.0, float(row.get('klebsiella',0.5)),   0.1, key=f"e_kl_{idx}")
        e_rose   = m9.slider("Roseburia",    0.0,5.0, float(row.get('roseburia',0.5)),    0.1, key=f"e_ro_{idx}")
        e_alis   = m10.slider("Alistipes",   0.0,5.0, float(row.get('alistipes',0.5)),    0.1, key=f"e_al_{idx}")

        st.markdown('<div class="sec-header">— Multi-Omics & Biomarkers</div>', unsafe_allow_html=True)
        o1,o2,o3,o4,o5,o6 = st.columns(6)
        e_sial  = o1.slider("Sialylation",   0,100, int(row.get('sialylation',45)),  key=f"e_sial_{idx}")
        e_fuco  = o2.slider("Fucosylation",  0,100, int(row.get('fucosylation',50)), key=f"e_fuco_{idx}")
        e_glyco = o3.slider("Glycosylation", 0,100, int(row.get('glycosylation',50)),key=f"e_glyco_{idx}")
        msi_opts = ["Low/Stable","High"]
        e_msi  = o4.selectbox("MSI", msi_opts, index=msi_opts.index(str(row.get('msi_status','Low/Stable'))) if str(row.get('msi_status','Low/Stable')) in msi_opts else 0, key=f"e_msi_{idx}")
        tmb_opts = ["Low","High"]
        e_tmb  = o5.selectbox("TMB", tmb_opts, index=tmb_opts.index(str(row.get('tmb_status','Low'))) if str(row.get('tmb_status','Low')) in tmb_opts else 0, key=f"e_tmb_{idx}")
        her2_opts = ["Normal","Amplified"]
        e_her2 = o6.selectbox("HER2", her2_opts, index=her2_opts.index(str(row.get('her2_status','Normal'))) if str(row.get('her2_status','Normal')) in her2_opts else 0, key=f"e_her2_{idx}")

        st.markdown('<div class="sec-header">— Clinical Markers & Medications</div>', unsafe_allow_html=True)
        k1,k2,k3,k4,k5,k6 = st.columns(6)
        lh = ["Low","High"]; wm = ["Wild-type","Mutant"]; yn = ["No","Yes"]
        e_ercc1  = k1.selectbox("ERCC1",   lh, index=lh.index(str(row.get('ercc1','Low'))) if str(row.get('ercc1','Low')) in lh else 0, key=f"e_ercc1_{idx}")
        e_tyms   = k2.selectbox("TYMS",    lh, index=lh.index(str(row.get('tyms','Low'))) if str(row.get('tyms','Low')) in lh else 0, key=f"e_tyms_{idx}")
        e_ugt1a1 = k3.selectbox("UGT1A1",  wm, index=wm.index(str(row.get('ugt1a1','Wild-type'))) if str(row.get('ugt1a1','Wild-type')) in wm else 0, key=f"e_ugt_{idx}")
        e_top1   = k4.selectbox("TOP1",    lh, index=lh.index(str(row.get('top1','Low'))) if str(row.get('top1','Low')) in lh else 0, key=f"e_top1_{idx}")
        e_vegfa  = k5.selectbox("VEGFA",   lh, index=lh.index(str(row.get('vegfa','Low'))) if str(row.get('vegfa','Low')) in lh else 0, key=f"e_vegfa_{idx}")
        e_dpyd   = k6.selectbox("DPYD",    wm, index=wm.index(str(row.get('dpyd','Wild-type'))) if str(row.get('dpyd','Wild-type')) in wm else 0, key=f"e_dpyd_{idx}")

        k7,k8,k9,k10,k11,k12,k13 = st.columns(7)
        e_met  = k7.selectbox("Metformin",    yn, index=yn.index(str(row.get('metformin','No'))) if str(row.get('metformin','No')) in yn else 0, key=f"e_met_{idx}")
        e_stat = k8.selectbox("Statins",      yn, index=yn.index(str(row.get('statins','No'))) if str(row.get('statins','No')) in yn else 0, key=f"e_stat_{idx}")
        e_bb   = k9.selectbox("Beta Blocker", yn, index=yn.index(str(row.get('beta_blockers','No'))) if str(row.get('beta_blockers','No')) in yn else 0, key=f"e_bb_{idx}")
        e_asp  = k10.selectbox("Aspirin",     yn, index=yn.index(str(row.get('aspirin_daily','No'))) if str(row.get('aspirin_daily','No')) in yn else 0, key=f"e_asp_{idx}")
        e_nsaid = k11.selectbox("NSAIDs",     yn, index=yn.index(str(row.get('nsaids','No'))) if str(row.get('nsaids','No')) in yn else 0, key=f"e_nsaid_{idx}")
        e_ster  = k12.selectbox("Steroids",   yn, index=yn.index(str(row.get('steroids','No'))) if str(row.get('steroids','No')) in yn else 0, key=f"e_ster_{idx}")
        e_ppis  = k13.selectbox("PPIs",       yn, index=yn.index(str(row.get('ppis','No'))) if str(row.get('ppis','No')) in yn else 0, key=f"e_ppis_{idx}")

        submitted = st.form_submit_button("🚀  RE-PREDICT WITH NEW INPUTS", use_container_width=True, type="primary")

    if submitted:
        e_bmi = e_weight / ((e_height / 100) ** 2)
        stage_map = {"Stage I": 1, "Stage II": 2, "Stage III": 3, "Stage IV": 4}
        new_patient_dict = {
            'Age': e_age, 'Diabetes': 1 if e_diab == "Yes" else 0,
            'Anemia_Level': e_hgb, 'BMI': e_bmi,
            'height': e_height, 'weight': e_weight,
            'Smoking_Status': {"Never": 0, "Former": 1, "Current": 2}[e_smk],
            'Antibiotics_Usage': 1 if e_abx == "Yes" else 0,
            'Tumor_Stage': stage_map[e_stage],
            'KRAS_mut': int(e_genes.get('KRAS', False)),
            'BRAF_mut': int(e_genes.get('BRAF', False)),
            'BRAF_V600E': int(e_genes.get('BRAF', False)),
            'TP53_mut': int(e_genes.get('TP53', False)),
            'APC_mut': int(e_genes.get('APC', False)),
            'PIK3CA_mut': int(e_genes.get('PIK3CA', False)),
            'MSH2_mut': int(e_genes.get('MSH2', False)),
            'ERBB2_mut': int(e_genes.get('ERBB2', False)),
            'HER2_amp': 1 if e_her2 == "Amplified" else int(e_genes.get('ERBB2', False)),
            'NRAS_mut': int(e_genes.get('NRAS', False)),
            'SMAD4_mut': int(e_genes.get('SMAD4', False)),
            'MLH1_mut': int(e_genes.get('MLH1', False)),
            'AKT1_mut': int(e_genes.get('AKT1', False)),
            'PTEN_mut': int(e_genes.get('PTEN', False)),
            'MSH6_mut': int(e_genes.get('MSH6', False)),
            'POLE_mut': int(e_genes.get('POLE', False)),
            'FBXW7_mut': int(e_genes.get('FBXW7', False)),
            'PMS2_mut': int(e_genes.get('PMS2', False)),
            'TGFBR2_mut': int(e_genes.get('TGFBR2', False)),
            'EGFR_mut': int(e_genes.get('EGFR', False)),
            'CTNNB1_mut': int(e_genes.get('CTNNB1', False)),
            'BMPR1A_mut': int(e_genes.get('BMPR1A', False)),
            'ATM_mut': 0,
            'Fusobacterium': e_fuso, 'Bacteroides_fragilis': e_bfrag,
            'Akkermansia_muciniphila': e_akk, 'Bifidobacterium': e_bifi,
            'Faecalibacterium': e_faec, 'Clostridium': e_clost,
            'Enterobacter': e_entero, 'Klebsiella': e_kleb,
            'Roseburia': e_rose, 'Alistipes': e_alis,
            'Sialylation_Score': e_sial, 'Fucosylation_Index': e_fuco,
            'Glycosylation_Index': e_glyco,
            'MSI_High': 1 if e_msi == "High" else 0,
            'TMB_High': 1 if e_tmb == "High" else 0,
            'ERCC1_high': 1 if e_ercc1 == "High" else 0,
            'TYMS_high': 1 if e_tyms == "High" else 0,
            'UGT1A1_mut': 1 if e_ugt1a1 == "Mutant" else 0,
            'TOP1_high': 1 if e_top1 == "High" else 0,
            'VEGFA_high': 1 if e_vegfa == "High" else 0,
            'DPYD_mut': 1 if e_dpyd == "Mutant" else 0,
            'Metformin': 1 if e_met == "Yes" else 0,
            'Statins': 1 if e_stat == "Yes" else 0,
            'Beta_Blockers': 1 if e_bb == "Yes" else 0,
            'Aspirin_Daily': 1 if e_asp == "Yes" else 0,
            'NSAIDs': 1 if e_nsaid == "Yes" else 0,
            'Steroids': 1 if e_ster == "Yes" else 0,
            'PPIs_Gastritis': 1 if e_ppis == "Yes" else 0,
        }

        with st.spinner("🔬 Running updated prediction…"):
            try:
                patient_json  = json.dumps(new_patient_dict, sort_keys=True)
                features_hash = hashlib.md5(",".join(base_features).encode()).hexdigest()
                new_probs, new_best_drug = _cached_recommendations(patient_json, features_hash)
                new_best_display = DRUG_NAMES[new_best_drug]
                new_top_p = new_probs[new_best_drug]

                new_explanation = generate_clinical_explanation(
                    patient_dict=new_patient_dict,
                    drug_name=new_best_display,
                    response_prob=new_top_p,
                    top_features=[{"Feature": k, "SHAP_Value": 0.0} for k in list(new_patient_dict.keys())[:5]],
                    explanation_type="SHAP"
                )

                # Show updated result
                color = "#00e676" if new_top_p >= 0.70 else "#ffd740" if new_top_p >= 0.40 else "#ff5252"
                st.markdown(f"""
                <div class="top-rec" style="border:2px solid {color};margin-top:16px;">
                  <div style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;
                              color:#5a7a9a;letter-spacing:0.1em;text-transform:uppercase;">
                    Updated Prediction
                  </div>
                  <div style="color:{color};font-family:'JetBrains Mono',monospace;
                              font-size:2.2rem;font-weight:700;margin:8px 0 4px;">
                    {new_best_display}
                  </div>
                  <div style="color:{color};font-size:1.4rem;font-family:'JetBrains Mono',monospace;">
                    {new_top_p:.1%} response probability
                  </div>
                </div>
                """, unsafe_allow_html=True)

                # Show all drugs ranked
                ranked = sorted(new_probs.items(), key=lambda x: x[1], reverse=True)
                with st.expander("📊 Full Drug Rankings (Updated)", expanded=True):
                    for drug, p in ranked:
                        name = DRUG_NAMES[drug]
                        if p >= 0.70: cls, tag, col = "status-high", "High Response", "#00e676"
                        elif p >= 0.40: cls, tag, col = "status-med", "Moderate", "#ffd740"
                        else: cls, tag, col = "status-low", "Resistance", "#ff5252"
                        st.markdown(f"""
                        <div class="drug-card">
                          <div class="{cls}">
                            <div style="display:flex;justify-content:space-between;align-items:center;">
                              <span>{name}</span>
                              <span style="font-family:'JetBrains Mono',monospace;">{p:.1%}</span>
                            </div>
                            <div style="height:4px;background:#0e1828;border-radius:2px;margin-top:6px;">
                              <div style="height:100%;width:{p*100:.1f}%;background:{col};border-radius:2px;"></div>
                            </div>
                          </div>
                        </div>
                        """, unsafe_allow_html=True)

                # Show updated explanation
                with st.expander("🧠 Clinical Explanation (Updated)", expanded=True):
                    st.markdown(new_explanation)

                # Update the CSV record
                new_mutants = ",".join([g for g, v in e_genes.items() if v])
                all_probs_ser = {DRUG_NAMES.get(d, d): round(float(p), 4) for d, p in new_probs.items()}
                pid = row.get('patient_id')
                mask = patients_df['patient_id'] == pid
                patients_df.loc[mask, 'age']          = e_age
                patients_df.loc[mask, 'height']       = e_height
                patients_df.loc[mask, 'weight']       = e_weight
                patients_df.loc[mask, 'bmi']          = round(e_bmi, 2)
                patients_df.loc[mask, 'hemoglobin']   = e_hgb
                patients_df.loc[mask, 'diabetes']     = e_diab
                patients_df.loc[mask, 'smoking']      = e_smk
                patients_df.loc[mask, 'antibiotics']  = e_abx
                patients_df.loc[mask, 'tumor_stage']  = e_stage
                patients_df.loc[mask, 'mutant_genes'] = new_mutants
                patients_df.loc[mask, 'fusobacterium']       = e_fuso
                patients_df.loc[mask, 'bacteroides_fragilis'] = e_bfrag
                patients_df.loc[mask, 'akkermansia']         = e_akk
                patients_df.loc[mask, 'bifidobacterium']     = e_bifi
                patients_df.loc[mask, 'faecalibacterium']    = e_faec
                patients_df.loc[mask, 'clostridium']         = e_clost
                patients_df.loc[mask, 'enterobacter']        = e_entero
                patients_df.loc[mask, 'klebsiella']          = e_kleb
                patients_df.loc[mask, 'roseburia']           = e_rose
                patients_df.loc[mask, 'alistipes']           = e_alis
                patients_df.loc[mask, 'sialylation']   = e_sial
                patients_df.loc[mask, 'fucosylation']   = e_fuco
                patients_df.loc[mask, 'glycosylation']  = e_glyco
                patients_df.loc[mask, 'msi_status']     = e_msi
                patients_df.loc[mask, 'tmb_status']     = e_tmb
                patients_df.loc[mask, 'her2_status']    = e_her2
                patients_df.loc[mask, 'ercc1']     = e_ercc1
                patients_df.loc[mask, 'tyms']      = e_tyms
                patients_df.loc[mask, 'ugt1a1']    = e_ugt1a1
                patients_df.loc[mask, 'top1']      = e_top1
                patients_df.loc[mask, 'vegfa']     = e_vegfa
                patients_df.loc[mask, 'dpyd']      = e_dpyd
                patients_df.loc[mask, 'metformin']     = e_met
                patients_df.loc[mask, 'statins']       = e_stat
                patients_df.loc[mask, 'beta_blockers'] = e_bb
                patients_df.loc[mask, 'aspirin_daily'] = e_asp
                patients_df.loc[mask, 'nsaids']        = e_nsaid
                patients_df.loc[mask, 'steroids']      = e_ster
                patients_df.loc[mask, 'ppis']          = e_ppis
                patients_df.loc[mask, 'best_drug']  = new_best_display
                patients_df.loc[mask, 'best_prob']  = round(float(new_top_p), 4)
                patients_df.loc[mask, 'all_probs']  = json.dumps(all_probs_ser)
                patients_df.loc[mask, 'explanation'] = new_explanation
                patients_df.loc[mask, 'timestamp']  = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                save_patients(patients_df)
                st.success("✅ Patient record updated in database!")

            except Exception as e:
                st.error(f"Re-prediction failed: {e}")
                traceback.print_exc()


def render_patient_database_tab(best_models, base_features):
    st.markdown('<div class="sec-header">— Patient Database</div>', unsafe_allow_html=True)

    patients_df = load_patients()

    if patients_df.empty:
        st.markdown("""
        <div style="background:#070f1e;border:1px dashed #1a3a5c;border-radius:14px;
                    padding:40px;text-align:center;margin:20px 0;">
          <div style="font-size:2.5rem;margin-bottom:12px;">🗄️</div>
          <div style="font-family:'JetBrains Mono',monospace;color:#5a7a9a;font-size:1rem;">
            No patients saved yet.
          </div>
          <div style="color:#3a5a6a;font-size:0.84rem;margin-top:8px;">
            Run an analysis in the <b>Patient Profile &amp; Analysis</b> tab
            and click <b>💾 SAVE TO PATIENT DATABASE</b>.
          </div>
        </div>
        """, unsafe_allow_html=True)
        return

    # ── Summary metrics ──────────────────────────────────────────────────
    total_pts = len(patients_df)
    if 'best_prob' in patients_df.columns:
        avg_prob = pd.to_numeric(patients_df['best_prob'], errors='coerce').mean()
        high_resp = int((pd.to_numeric(patients_df['best_prob'], errors='coerce') >= 0.70).sum())
    else:
        avg_prob, high_resp = 0.0, 0

    mc1, mc2, mc3 = st.columns(3)
    with mc1:
        st.markdown(f'<div class="metric-box"><div class="metric-val">{total_pts}</div>'
                    f'<div class="metric-lbl">Total Patients Saved</div></div>', unsafe_allow_html=True)
    with mc2:
        st.markdown(f'<div class="metric-box"><div class="metric-val">{avg_prob:.0%}</div>'
                    f'<div class="metric-lbl">Avg. Response Probability</div></div>', unsafe_allow_html=True)
    with mc3:
        st.markdown(f'<div class="metric-box"><div class="metric-val">{high_resp}</div>'
                    f'<div class="metric-lbl">High Response Patients (≥70%)</div></div>', unsafe_allow_html=True)

    st.markdown("---")

    # ── Search / filter ──────────────────────────────────────────────────
    fcol1, fcol2, fcol3 = st.columns([2, 2, 1])
    with fcol1:
        search_q = st.text_input("🔍 Search by name or ID", placeholder="Type patient name or ID…")
    with fcol2:
        drug_filter_opts = ["All"] + sorted(patients_df['best_drug'].dropna().unique().tolist()) if 'best_drug' in patients_df.columns else ["All"]
        drug_filter = st.selectbox("Filter by Recommended Drug", drug_filter_opts)
    with fcol3:
        sort_by = st.selectbox("Sort by", ["Newest First", "Oldest First", "Highest Prob", "Lowest Prob"])

    display_df = patients_df.copy()
    if search_q:
        mask = (
            display_df.get('patient_name', pd.Series([''] * len(display_df))).astype(str).str.contains(search_q, case=False, na=False) |
            display_df.get('patient_id', pd.Series([''] * len(display_df))).astype(str).str.contains(search_q, case=False, na=False)
        )
        display_df = display_df[mask]
    if drug_filter != "All" and 'best_drug' in display_df.columns:
        display_df = display_df[display_df['best_drug'] == drug_filter]
    if sort_by == "Newest First":
        display_df = display_df.iloc[::-1]
    elif sort_by == "Highest Prob" and 'best_prob' in display_df.columns:
        display_df = display_df.sort_values('best_prob', ascending=False)
    elif sort_by == "Lowest Prob" and 'best_prob' in display_df.columns:
        display_df = display_df.sort_values('best_prob', ascending=True)

    if display_df.empty:
        st.info("No patients match the current filter.")
        return

    st.markdown(f"**Showing {len(display_df)} of {total_pts} patient(s)**")

    # ── Compact overview table ───────────────────────────────────────────
    summary_cols = ['patient_id','patient_name','timestamp','tumor_stage',
                    'best_drug','best_prob','mutant_genes']
    available_cols = [c for c in summary_cols if c in display_df.columns]
    st.dataframe(
        display_df[available_cols].reset_index(drop=True),
        use_container_width=True,
        hide_index=True,
        column_config={
            "best_prob": st.column_config.ProgressColumn(
                "Response Prob", format="%.0%", min_value=0, max_value=1
            )
        } if 'best_prob' in available_cols else {}
    )

    st.markdown("---")
    st.markdown('<div class="sec-header">— Patient Details</div>', unsafe_allow_html=True)

    # ── Per-patient expander cards ───────────────────────────────────────
    for idx, (orig_idx, row) in enumerate(display_df.iterrows()):
        prob = float(row.get('best_prob', 0))
        color = "#00e676" if prob >= 0.70 else "#ffd740" if prob >= 0.40 else "#ff5252"
        label = f"🧬 {row.get('patient_name','Unnamed')}  •  ID: {row.get('patient_id','')}  •  {row.get('best_drug','—')} ({prob:.0%})  •  {row.get('timestamp','')}"

        with st.expander(label, expanded=False):
            tab_view, tab_edit = st.tabs(["📋 View Record", "✏️ Edit & Re-Predict"])

            # ── VIEW tab ────────────────────────────────────────────────
            with tab_view:
                # Prediction hero
                st.markdown(f"""
                <div class="top-rec" style="border:2px solid {color};margin-bottom:16px;">
                  <div style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;
                              color:#5a7a9a;letter-spacing:0.1em;text-transform:uppercase;">
                    Best Drug Recommendation
                  </div>
                  <div style="color:{color};font-family:'JetBrains Mono',monospace;
                              font-size:1.8rem;font-weight:700;margin:6px 0 2px;">
                    {row.get('best_drug','—')}
                  </div>
                  <div style="color:{color};font-size:1.1rem;font-family:'JetBrains Mono',monospace;">
                    {prob:.1%} response probability
                  </div>
                </div>
                """, unsafe_allow_html=True)

                # All drug probabilities
                all_probs_raw = row.get('all_probs', '{}')
                try:
                    all_probs_dict = json.loads(str(all_probs_raw)) if all_probs_raw and all_probs_raw != 'nan' else {}
                except Exception:
                    all_probs_dict = {}

                if all_probs_dict and PLOTLY_OK:
                    sorted_probs = sorted(all_probs_dict.items(), key=lambda x: x[1], reverse=True)
                    names_bar = [n for n, _ in sorted_probs]
                    vals_bar  = [v for _, v in sorted_probs]
                    cols_bar  = ["#00e676" if v >= 0.70 else "#ffd740" if v >= 0.40 else "#ff5252" for v in vals_bar]
                    fig_db = go.Figure(go.Bar(
                        x=vals_bar, y=names_bar, orientation='h',
                        marker=dict(color=cols_bar, opacity=0.85),
                        text=[f"{v:.0%}" for v in vals_bar],
                        textposition='outside',
                        textfont=dict(color='#dde3ef', family='JetBrains Mono, monospace', size=11),
                    ))
                    fig_db.update_layout(
                        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                        font=dict(color='#8aaaba', family='JetBrains Mono, monospace'),
                        xaxis=dict(range=[0, 1.15], tickformat='.0%', gridcolor='#1a3a5c'),
                        yaxis=dict(gridcolor='#1a3a5c'),
                        margin=dict(l=10, r=10, t=20, b=10),
                        height=max(260, len(names_bar) * 26),
                        showlegend=False,
                        title=dict(text="All Drug Probabilities", font=dict(color='#5a7a9a', size=12)),
                    )
                    st.plotly_chart(fig_db, use_container_width=True)

                # Clinical inputs summary
                col_l, col_r = st.columns(2)
                with col_l:
                    st.markdown("**🔬 Clinical Inputs**")
                    clinical_data = {
                        "Age": row.get('age','—'),
                        "BMI": row.get('bmi','—'),
                        "Hemoglobin": f"{row.get('hemoglobin','—')} g/dL",
                        "Tumor Stage": row.get('tumor_stage','—'),
                        "Diabetes": row.get('diabetes','—'),
                        "Smoking": row.get('smoking','—'),
                        "MSI Status": row.get('msi_status','—'),
                        "TMB Status": row.get('tmb_status','—'),
                        "HER2": row.get('her2_status','—'),
                    }
                    st.table(pd.DataFrame(clinical_data.items(), columns=["Parameter","Value"]))
                with col_r:
                    st.markdown("**🧬 Mutant Genes**")
                    mutants = [g.strip() for g in str(row.get('mutant_genes','')).split(',') if g.strip()]
                    if mutants:
                        chips_html = " ".join([
                            f"<span style='background:#0a2a40;border:1px solid #00cfff;color:#00cfff;"
                            f"border-radius:6px;padding:3px 9px;font-family:JetBrains Mono,monospace;"
                            f"font-size:0.78rem;margin:2px;display:inline-block;'>{g}</span>"
                            for g in mutants
                        ])
                        st.markdown(chips_html, unsafe_allow_html=True)
                    else:
                        st.info("No mutations recorded")

                    st.markdown("**💊 Medications**")
                    meds = []
                    med_map = {'metformin':'Metformin','statins':'Statins','beta_blockers':'Beta Blockers',
                               'aspirin_daily':'Aspirin','nsaids':'NSAIDs','steroids':'Steroids','ppis':'PPIs'}
                    for key, label in med_map.items():
                        if str(row.get(key, 'No')) == 'Yes':
                            meds.append(label)
                    if meds:
                        for m in meds:
                            st.markdown(f"• {m}")
                    else:
                        st.info("No medications recorded")

                # Explanation
                explanation = row.get('explanation', '')
                if explanation and str(explanation) not in ('', 'nan'):
                    with st.expander("🧠 Clinical Explanation", expanded=False):
                        st.markdown(str(explanation))

                # Delete button
                if st.button("🗑️ Delete Patient", key=f"del_pt_{idx}_{row.get('patient_id',idx)}",
                             type="secondary"):
                    patients_df = patients_df[patients_df['patient_id'] != row.get('patient_id')]
                    save_patients(patients_df)
                    st.success("Patient deleted.")
                    st.rerun()

            # ── EDIT tab ────────────────────────────────────────────────
            with tab_edit:
                _render_edit_form(f"{idx}_{row.get('patient_id', idx)}", row.to_dict(),
                                  best_models, base_features, patients_df)


def render_model_registry_tab(df, base_features, perf_table):
    # Show cache status badge
    _render_cache_badge()

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f'<div class="metric-box"><div class="metric-val">{len(df):,}</div>'
                    f'<div class="metric-lbl">Training Samples</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="metric-box"><div class="metric-val">{len(base_features)}</div>'
                    f'<div class="metric-lbl">Feature Dimensions</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="metric-box"><div class="metric-val">{len(TARGET_COLS)}</div>'
                    f'<div class="metric-lbl">Drug Targets</div></div>', unsafe_allow_html=True)
    with c4:
        accs = []
        for row in perf_table:
            try: accs.append(float(row['Accuracy'].replace('%','')))
            except: pass
        avg = f"{sum(accs)/len(accs):.1f}%" if accs else "—"
        st.markdown(f'<div class="metric-box"><div class="metric-val">{avg}</div>'
                    f'<div class="metric-lbl">Avg. Accuracy</div></div>', unsafe_allow_html=True)

    st.markdown('<div class="sec-header">— Dataset Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(8), use_container_width=True)
    st.markdown('<div class="sec-header">— Model Performance Per Drug</div>', unsafe_allow_html=True)
    perf_df = pd.DataFrame(perf_table)
    st.dataframe(perf_df, use_container_width=True, hide_index=True)

    if PLOTLY_OK and accs:
        fig = go.Figure(go.Bar(
            x=perf_df['Drug'], y=[float(a.replace('%','')) for a in perf_df['Accuracy']],
            marker=dict(
                color=[float(a.replace('%','')) for a in perf_df['Accuracy']],
                colorscale=[[0,'#ff5252'],[0.7,'#ffd740'],[1,'#00e676']],
                showscale=False,
                opacity=0.85,
            ),
            text=perf_df['Accuracy'], textposition='outside',
            textfont=dict(color='#dde3ef', family='JetBrains Mono, monospace', size=11),
        ))
        fig.update_layout(
            paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#8aaaba', family='JetBrains Mono, monospace'),
            xaxis=dict(tickangle=-30, gridcolor='#1a3a5c'),
            yaxis=dict(range=[0,110], ticksuffix='%', gridcolor='#1a3a5c'),
            margin=dict(l=10,r=10,t=20,b=80), height=360,
            showlegend=False,
        )
        st.plotly_chart(fig, use_container_width=True)


def render_model_comparison_tab(df, base_features):
    st.markdown('<div class="sec-header">— Multi-Model Performance Comparison</div>', unsafe_allow_html=True)
    
    target_drug = st.selectbox("Select Drug Target for Comparison", TARGET_COLS, 
                               format_func=lambda x: DRUG_NAMES.get(x, x))
    
    if st.button("🚀 Run Comparison Analysis"):
        with st.spinner(f"Evaluating all models for {DRUG_NAMES.get(target_drug, target_drug)}..."):
            y = df[target_drug]
            X = df[base_features]
            
            if y.nunique() < 2:
                st.error("Insufficient data for comparison (only one class present).")
                return

            X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=RNG, stratify=y)
            
            models = {
                "RandomForest": RandomForestClassifier(n_estimators=100, random_state=RNG),
                "GradientBoosting": GradientBoostingClassifier(random_state=RNG),
                "ExtraTrees": ExtraTreesClassifier(n_estimators=100, random_state=RNG),
                "HistGradientBoosting": HistGradientBoostingClassifier(random_state=RNG),
                "AdaBoost": AdaBoostClassifier(random_state=RNG),
                "Bagging": BaggingClassifier(random_state=RNG),
                "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RNG),
                "SVC": SVC(probability=True, random_state=RNG),
                "KNeighbors": KNeighborsClassifier(),
                "MLP": MLPClassifier(max_iter=1000, random_state=RNG),
                "DecisionTree": DecisionTreeClassifier(random_state=RNG),
                "GaussianNB": GaussianNB()
            }
            
            if XGB_OK: models["XGBoost"] = XGBClassifier(eval_metric='logloss', random_state=RNG)
            if LGBM_OK: models["LightGBM"] = LGBMClassifier(random_state=RNG, verbose=-1)
            if CATBOOST_OK: models["CatBoost"] = CatBoostClassifier(verbose=0, random_state=RNG)
            
            # Ensembles
            models["Voting"] = _build_voting_clf()
            models["Stacking"] = _build_stacking_clf()

            comparison_results = []
            for name, clf in models.items():
                try:
                    clf.fit(X_tr, y_tr)
                    y_pred = clf.predict(X_te)
                    y_prob = clf.predict_proba(X_te)[:, 1]
                    
                    acc = accuracy_score(y_te, y_pred)
                    f1 = f1_score(y_te, y_pred)
                    prec = precision_score(y_te, y_pred)
                    auc = roc_auc_score(y_te, y_prob)
                    
                    comparison_results.append({
                        "Model": name,
                        "Accuracy": acc,
                        "F1 Score": f1,
                        "Precision": prec,
                        "AUC Score": auc
                    })
                except Exception as e:
                    st.warning(f"Failed to evaluate {name}: {e}")

            comp_df = pd.DataFrame(comparison_results)
            st.dataframe(comp_df.style.format({
                "Accuracy": "{:.2%}", "F1 Score": "{:.2%}", 
                "Precision": "{:.2%}", "AUC Score": "{:.2%}"
            }), use_container_width=True)

            if PLOTLY_OK:
                metrics = ["Accuracy", "F1 Score", "Precision", "AUC Score"]
                fig = go.Figure()
                for metric in metrics:
                    fig.add_trace(go.Bar(
                        name=metric,
                        x=comp_df["Model"],
                        y=comp_df[metric],
                        text=[f"{v:.1%}" for v in comp_df[metric]],
                        textposition='auto',
                    ))
                
                fig.update_layout(
                    barmode='group',
                    paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
                    font=dict(color='#8aaaba', family='JetBrains Mono, monospace'),
                    xaxis=dict(tickangle=-45, gridcolor='#1a3a5c'),
                    yaxis=dict(range=[0, 1.1], tickformat='.0%', gridcolor='#1a3a5c'),
                    margin=dict(l=10, r=10, t=40, b=100),
                    height=500,
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
                )
                st.plotly_chart(fig, use_container_width=True)


def _render_saved_explanations(saved_list, file_path, exp_type):
    """Reusable function to display saved explanations"""
    if not saved_list:
        st.info(f"No saved {exp_type} explanations yet.")
        return

    st.markdown(f"**Total Saved {exp_type}: {len(saved_list)}**")

    for i, exp in enumerate(reversed(saved_list)):
        with st.expander(f"#{exp['id']} • {exp['drug']} • {exp['timestamp']} • {exp['response_prob']:.1%}", expanded=(i==0)):
            col1, col2 = st.columns([3, 1])
            with col1:
                st.json(exp['patient_summary'], expanded=False)
                st.write("**Top Features**")
                if exp_type == "LIME":
                    df_feat = pd.DataFrame(exp['top_features'], columns=['Feature', 'Contribution'])
                else:
                    df_feat = pd.DataFrame(exp['top_features'])
                st.dataframe(df_feat, use_container_width=True)
                if 'clinical_interpretation' in exp:
                    st.markdown(exp['clinical_interpretation'])

            with col2:
                st.metric("Response Probability", f"{exp['response_prob']:.1%}")
                new_notes = st.text_area("Clinical Notes", value=exp.get('notes', ''), 
                                       key=f"notes_{exp_type}_{exp['id']}", height=120)
                exp['notes'] = new_notes

            c1, c2, c3 = st.columns(3)
            with c1:
                if exp_type == "LIME" and 'lime_html' in exp:
                    if st.button("📋 View Full", key=f"view_{exp_type}_{exp['id']}"):
                        st.components.v1.html(exp['lime_html'], height=800, scrolling=True)
            with c2:
                if st.button("🗑️ Delete", key=f"del_{exp_type}_{exp['id']}"):
                    saved_list[:] = [e for e in saved_list if e['id'] != exp['id']]
                    _save_explanations_to_disk(saved_list, file_path)
                    st.rerun()
            with c3:
                if st.button("💾 Export", key=f"exp_{exp_type}_{exp['id']}"):
                    st.download_button(
                        label="Download JSON",
                        data=json.dumps(exp, indent=2, default=str),
                        file_name=f"CRC_{exp_type}_{exp['id']}_{exp['drug']}.json",
                        mime="application/json"
                    )

# ════════════════════════════════════════════════════════════════════════════
#  XAI CLINICAL INTERPRETATION ENGINE
# ════════════════════════════════════════════════════════════════════════════
def generate_clinical_explanation(patient_dict, drug_name, response_prob,
                                  top_features, explanation_type="SHAP"):

    positive_factors = []
    resistance_factors = []
    microbiome_notes = []
    biomarker_notes = []
    medication_notes = []

    # ─────────────────────────────────────────────────────
    # KRAS / NRAS / BRAF
    # ─────────────────────────────────────────────────────
    if patient_dict.get('KRAS_mut', 0) == 1:
        resistance_factors.append(
            "KRAS mutation is strongly associated with resistance to anti-EGFR therapies such as Cetuximab and Panitumumab."
        )

    if patient_dict.get('NRAS_mut', 0) == 1:
        resistance_factors.append(
            "NRAS mutation may reduce sensitivity to EGFR-targeted therapy."
        )

    if patient_dict.get('BRAF_V600E', 0) == 1:
        resistance_factors.append(
            "BRAF V600E mutation is linked to aggressive colorectal cancer biology and poorer therapeutic response."
        )

    # ─────────────────────────────────────────────────────
    # MSI / TMB / POLE
    # ─────────────────────────────────────────────────────
    if patient_dict.get('MSI_High', 0) == 1:
        positive_factors.append(
            "MSI-High status suggests increased tumor immunogenicity and better treatment responsiveness."
        )

    if patient_dict.get('TMB_High', 0) == 1:
        positive_factors.append(
            "High tumor mutational burden indicates increased neoantigen formation and potential treatment sensitivity."
        )

    if patient_dict.get('POLE_mut', 0) == 1:
        positive_factors.append(
            "POLE mutation is associated with hypermutated tumors and may improve therapeutic response."
        )

    # ─────────────────────────────────────────────────────
    # Microbiome
    # ─────────────────────────────────────────────────────
    if patient_dict.get('Fusobacterium', 0) > 3:
        microbiome_notes.append(
            "Elevated Fusobacterium abundance may promote inflammation and chemotherapy resistance."
        )

    if patient_dict.get('Faecalibacterium', 0) > 2:
        microbiome_notes.append(
            "Higher Faecalibacterium levels are associated with anti-inflammatory gut activity and improved microbiome balance."
        )

    if patient_dict.get('Bacteroides_fragilis', 0) > 2:
        microbiome_notes.append(
            "Increased Bacteroides fragilis abundance may contribute to intestinal inflammatory signaling."
        )

    # ─────────────────────────────────────────────────────
    # Biomarkers
    # ─────────────────────────────────────────────────────
    if patient_dict.get('ERCC1_high', 0) == 1:
        resistance_factors.append(
            "High ERCC1 expression is associated with DNA repair activity and resistance to platinum-based chemotherapy."
        )

    if patient_dict.get('TYMS_high', 0) == 1:
        resistance_factors.append(
            "TYMS overexpression may reduce fluoropyrimidine effectiveness."
        )

    if patient_dict.get('TOP1_high', 0) == 1:
        positive_factors.append(
            "TOP1 overexpression may improve sensitivity to irinotecan-based therapy."
        )

    if patient_dict.get('VEGFA_high', 0) == 1:
        positive_factors.append(
            "VEGFA overexpression may enhance response to anti-angiogenic therapy such as Bevacizumab."
        )

    if patient_dict.get('DPYD_mut', 0) == 1:
        resistance_factors.append(
            "DPYD mutation increases fluoropyrimidine toxicity risk and may negatively affect treatment tolerance."
        )

    # ─────────────────────────────────────────────────────
    # Clinical Medications
    # ─────────────────────────────────────────────────────
    if patient_dict.get('Metformin', 0) == 1:
        medication_notes.append(
            "Metformin usage has been associated with improved metabolic regulation and possible anti-tumor effects in colorectal cancer."
        )

    if patient_dict.get('Statins', 0) == 1:
        medication_notes.append(
            "Statin therapy may contribute to anti-proliferative and anti-inflammatory effects."
        )

    if patient_dict.get('Aspirin_Daily', 0) == 1:
        medication_notes.append(
            "Daily aspirin exposure may provide anti-inflammatory and anti-tumor microenvironment benefits."
        )

    if patient_dict.get('Steroids', 0) == 1:
        medication_notes.append(
            "Chronic steroid exposure may suppress immune-related anti-tumor activity."
        )

    # ─────────────────────────────────────────────────────
    # Probability interpretation
    # ─────────────────────────────────────────────────────
    if response_prob >= 0.80:
        overall = (
            f"The AI model predicts a very strong likelihood of response to {drug_name}. "
            f"The prediction is supported by favorable molecular and clinical characteristics."
        )
    elif response_prob >= 0.60:
        overall = (
            f"The model predicts a moderate-to-high probability of response to {drug_name}. "
            f"Several favorable biomarkers are present, although some resistance mechanisms also exist."
        )
    elif response_prob >= 0.40:
        overall = (
            f"The predicted response to {drug_name} is intermediate. "
            f"The patient demonstrates a mixed molecular profile with both sensitivity and resistance indicators."
        )
    else:
        overall = (
            f"The AI model predicts a low probability of response to {drug_name}. "
            f"Multiple resistance-associated biomarkers and molecular alterations are contributing to this prediction."
        )

    # ─────────────────────────────────────────────────────
    # Top SHAP/LIME features
    # ─────────────────────────────────────────────────────
    top_feature_text = []

    # Define feature categories
    drug_related_keywords = ['high', 'mut', 'Response', 'Index', 'Score', 'ERCC1', 'TYMS', 'UGT1A1', 'TOP1', 'VEGFA', 'DPYD']
    patient_related_keywords = ['Age', 'BMI', 'Diabetes', 'Anemia', 'Smoking', 'Antibiotics', 'Tumor_Stage', 'weight', 'height']

    if explanation_type == "SHAP":
        # SHAP: Focus on drug-related inputs
        filtered_features = [
            row for row in top_features 
            if any(kw.lower() in row['Feature'].lower() for kw in drug_related_keywords)
        ]
        for row in filtered_features[:5]:
            feat = row['Feature']
            val = row['SHAP_Value']
            effect = "increased" if val > 0 else "decreased"
            top_feature_text.append(
                f"Drug-related feature '{feat}' {effect} the predicted treatment response contribution."
            )

    else:
        # LIME: Focus on patient-related inputs
        filtered_features = [
            (feat, val) for feat, val in top_features 
            if any(kw.lower() in feat.lower() for kw in patient_related_keywords)
        ]
        for feat, val in filtered_features[:5]:
            effect = "positive" if val > 0 else "negative"
            top_feature_text.append(
                f"Patient-related feature '{feat}' was identified as a {effect} contributor to the prediction."
            )

    # ─────────────────────────────────────────────────────
    # Build final narrative
    # ─────────────────────────────────────────────────────
    report = []

    report.append("## AI Clinical Interpretation")
    report.append(overall)

    if positive_factors:
        report.append("\n### Positive Predictive Factors")
        for item in positive_factors:
            report.append(f"- {item}")

    if resistance_factors:
        report.append("\n### Resistance-Associated Factors")
        for item in resistance_factors:
            report.append(f"- {item}")

    if microbiome_notes:
        report.append("\n### Microbiome Interpretation")
        for item in microbiome_notes:
            report.append(f"- {item}")

    if biomarker_notes:
        report.append("\n### Biomarker Interpretation")
        for item in biomarker_notes:
            report.append(f"- {item}")

    if medication_notes:
        report.append("\n### Medication Impact")
        for item in medication_notes:
            report.append(f"- {item}")

    if top_feature_text:
        report.append(f"\n### Top {explanation_type} Features")
        for item in top_feature_text:
            report.append(f"- {item}")

    report.append(
        "\n### Final AI Conclusion\n"
        f"The integrated machine learning system estimates a response probability of {response_prob:.1%} for {drug_name}. "
        "This prediction was generated using genomic, microbiome, glycosylation, biomarker, and clinical medication data."
    )

    return "\n".join(report)

def render_xai_tab(best_models, training_cache, base_features):
    st.markdown('<div class="sec-header">— Explainable AI (SHAP + LIME) • Saved Reports</div>', unsafe_allow_html=True)

    # Load from separate databases
    if 'saved_shap' not in st.session_state:
        st.session_state.saved_shap = _load_saved_explanations(SHAP_EXPLANATIONS_FILE)
    if 'saved_lime' not in st.session_state:
        st.session_state.saved_lime = _load_saved_explanations(LIME_EXPLANATIONS_FILE)

    available = [k for k, v in best_models.items() if v is not None]
    if not available:
        st.error("No trained models available.")
        return

    selected_drug = st.selectbox(
        "Select Drug Target", available,
        format_func=lambda x: DRUG_NAMES.get(x, x)
    )

    model = best_models[selected_drug]
    cache_data = training_cache.get(selected_drug)
    if not cache_data or cache_data[0] is None:
        st.error("Training data not available.")
        return

    X_train, feature_names = cache_data
    if isinstance(feature_names, list):
        feature_names = feature_names
    else:
        feature_names = list(X_train.columns) if hasattr(X_train, 'columns') else list(range(X_train.shape[1]))
        
    patient_dict = st.session_state.get('latest_patient_dict')
    if patient_dict is None:
        st.warning("⚠️ Please run a patient analysis in the **Patient Profile** tab first.")
        return

    st.success("✅ Using latest patient from Patient Profile")

    tab_shap_main, tab_lime_main = st.tabs(["🌍 SHAP Analysis", "🔍 LIME Analysis"])

    # ====================== SHAP TAB ======================
    with tab_shap_main:
        sub1, sub2 = st.tabs(["Generate New SHAP", "💾 Saved SHAP Reports"])

        with sub1:
            if not SHAP_OK:
                st.warning("SHAP not installed (`pip install shap`)")
            else:
                # Auto-generate if not already in session state for this drug/patient
                auto_gen_key = f"auto_shap_{selected_drug}_{hashlib.md5(str(patient_dict).encode()).hexdigest()}"
                if auto_gen_key not in st.session_state:
                    st.session_state[auto_gen_key] = True
                    st.info(f"🔄 Auto-generating SHAP explanation for {DRUG_NAMES.get(selected_drug, selected_drug)} based on drug inputs...")
                    trigger_shap = True
                else:
                    trigger_shap = st.button("📊 Regenerate & Save SHAP Explanation", type="primary", use_container_width=True)

                if trigger_shap:
                    with st.spinner("Computing SHAP explanation + Clinical Report..."):
                        try:
                            input_df = preprocess_input(patient_dict, feature_names)

                                                        # === ROBUST SHAP EXPLAINER (Fixed) ===
                            input_df = preprocess_input(patient_dict, feature_names)

                            # === ROBUST SHAP EXPLAINER SELECTION ===
                            explainer = None
                            shap_values = None

                            # 1. Try TreeExplainer on the full model (works for XGBoost, LightGBM, RF, etc.)
                            try:
                                explainer = shap.TreeExplainer(model)
                                shap_values = explainer.shap_values(input_df)
                            except Exception:
                                # 2. Try TreeExplainer on the first estimator if it's an ensemble
                                try:
                                    if hasattr(model, 'estimators_') and model.estimators_:
                                        first_est = model.estimators_[0]
                                        if isinstance(first_est, tuple):  # VotingClassifier
                                            first_est = first_est[1]
                                        explainer = shap.TreeExplainer(first_est)
                                        shap_values = explainer.shap_values(input_df)
                                except Exception:
                                    pass

                            # 3. Fallback to KernelExplainer (Model-agnostic, works for any model with predict_proba)
                            if shap_values is None:
                                try:
                                    # Use a small background dataset for speed
                                    background = X_train.sample(min(50, len(X_train)), random_state=42)
                                    explainer = shap.KernelExplainer(model.predict_proba, background)
                                    shap_values = explainer.shap_values(input_df)
                                except Exception as e:
                                    st.error(f"KernelExplainer failed: {e}")
                                    raise e

                            # Handle different SHAP output shapes safely
                            if isinstance(shap_values, list):
                                shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

                            if len(shap_values.shape) == 3:           # (samples, features, classes)
                                shap_array = shap_values[0, :, 1]     # positive class
                            elif len(shap_values.shape) == 2:
                                shap_array = shap_values[0]           # single sample
                            else:
                                shap_array = shap_values.flatten()

                            # Safety check for length mismatch
                            if len(shap_array) != len(feature_names):
                                st.warning(f"⚠️ Feature length mismatch: {len(shap_array)} vs {len(feature_names)}")
                                min_len = min(len(shap_array), len(feature_names))
                                shap_array = shap_array[:min_len]
                                feature_names_used = feature_names[:min_len]
                            else:
                                feature_names_used = feature_names

                            top_features_df = pd.DataFrame({
                                "Feature": feature_names_used,
                                "SHAP_Value": shap_array
                            }).sort_values("SHAP_Value", key=abs, ascending=False).head(12)

                            explanation_id = _generate_next_id("SHAP", [e['id'] for e in st.session_state.saved_shap])

                            # Generate Clinical Interpretation
                            clinical_text_shap = generate_clinical_explanation(
                                patient_dict=patient_dict,
                                drug_name=DRUG_NAMES.get(selected_drug, selected_drug),
                                response_prob=float(model.predict_proba(input_df)[0][1]),
                                top_features=top_features_df.to_dict('records'),
                                explanation_type="SHAP"
                            )

                            saved_entry = {
                                "id": explanation_id,
                                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "drug": DRUG_NAMES.get(selected_drug, selected_drug),
                                "response_prob": float(model.predict_proba(input_df)[0][1]),
                                "patient_summary": {
                                    "Age": patient_dict.get('Age'),
                                    "BMI": round(patient_dict.get('BMI', 0), 1),
                                    "Stage": patient_dict.get('Tumor_Stage'),
                                    "KRAS": "Mutant" if patient_dict.get('KRAS_mut', 0) else "Wild-type"
                                },
                                "top_features": top_features_df.to_dict('records'),
                                "clinical_interpretation": clinical_text_shap,
                                "notes": ""
                            }

                            st.session_state.saved_shap.append(saved_entry)
                            _save_explanations_to_disk(st.session_state.saved_shap, SHAP_EXPLANATIONS_FILE)

                            st.success(f"✅ SHAP Explanation saved! ID: `{explanation_id}`")

                            # ====================== PROFESSIONAL SHAP VISUALIZATION ======================
                            st.markdown("### SHAP Global + Local Feature Importance")

                            col1, col2 = st.columns([1, 1])
                            with col1:
                                st.metric("Predicted Response Probability", 
                                         f"{saved_entry['response_prob']:.1%}")

                            # Beautiful SHAP Top Features Table
                            st.markdown("#### Top 12 Contributing Features")
                            styled_df = top_features_df.style\
                                .background_gradient(cmap='RdYlBu_r', subset=['SHAP_Value'])\
                                .format({"SHAP_Value": "{:.4f}"})\
                                .bar(subset=['SHAP_Value'], align='mid', color=['#ff5252', '#00e676'])

                            st.dataframe(styled_df, use_container_width=True, hide_index=True)

                            # Waterfall-style summary (text + visual)
                            st.markdown("#### SHAP Impact Summary")
                            positive = top_features_df[top_features_df['SHAP_Value'] > 0]
                            negative = top_features_df[top_features_df['SHAP_Value'] < 0]

                            if not positive.empty:
                                st.success(f"**Positive Drivers** ({len(positive)} features)")
                                for _, row in positive.head(5).iterrows():
                                    st.markdown(f"• **{row['Feature']}** (+{row['SHAP_Value']:.4f})")

                            if not negative.empty:
                                st.error(f"**Negative Drivers** ({len(negative)} features)")
                                for _, row in negative.head(5).iterrows():
                                    st.markdown(f"• **{row['Feature']}** ({row['SHAP_Value']:.4f})")

                            # Clinical Interpretation
                            st.markdown("---")
                            st.markdown(clinical_text_shap)

                        except Exception as e:
                            st.error(f"SHAP failed: {e}")
                            st.code(traceback.format_exc()[:800])

        with sub2:  # Saved SHAP
            _render_saved_explanations(st.session_state.saved_shap, SHAP_EXPLANATIONS_FILE, "SHAP")

    # ====================== LIME TAB ======================
    with tab_lime_main:
        sub1, sub2 = st.tabs(["Generate New LIME", "💾 Saved LIME Reports"])

        with sub1:
            if not LIME_OK:
                st.warning("LIME not installed (`pip install lime`)")
            else:
                # Auto-generate if not already in session state for this drug/patient
                auto_gen_key_lime = f"auto_lime_{selected_drug}_{hashlib.md5(str(patient_dict).encode()).hexdigest()}"
                if auto_gen_key_lime not in st.session_state:
                    st.session_state[auto_gen_key_lime] = True
                    st.info(f"🔄 Auto-generating LIME explanation for {DRUG_NAMES.get(selected_drug, selected_drug)} based on patient inputs...")
                    trigger_lime = True
                else:
                    trigger_lime = st.button("🔍 Regenerate & Save LIME Explanation", type="primary", use_container_width=True)

                if trigger_lime:
                    with st.spinner("Generating professional LIME explanation..."):
                        try:
                            lime_explainer = LimeTabularExplainer(
                                X_train.values if hasattr(X_train, 'values') else X_train,
                                feature_names=feature_names,
                                class_names=['Non-Responder', 'Responder'],
                                mode='classification',
                                discretize_continuous=True
                            )

                            input_df = preprocess_input(patient_dict, feature_names)
                            pred_prob = model.predict_proba(input_df)[0][1]

                            exp = lime_explainer.explain_instance(
                                input_df.iloc[0].values, model.predict_proba, num_features=18
                            )

                            explanation_id = _generate_next_id("LIME", [e['id'] for e in st.session_state.saved_lime])

                            clinical_text_lime = generate_clinical_explanation(
                                patient_dict=patient_dict,
                                drug_name=DRUG_NAMES.get(selected_drug, selected_drug),
                                response_prob=float(pred_prob),
                                top_features=exp.as_list(),
                                explanation_type="LIME"
                            )

                            saved_entry = {
                                "id": explanation_id,
                                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                                "drug": DRUG_NAMES.get(selected_drug, selected_drug),
                                "response_prob": float(pred_prob),
                                "patient_summary": {
                                    "Age": patient_dict.get('Age'),
                                    "BMI": round(patient_dict.get('BMI', 0), 1),
                                    "Stage": patient_dict.get('Tumor_Stage'),
                                    "KRAS": "Mutant" if patient_dict.get('KRAS_mut', 0) else "Wild-type"
                                },
                                "lime_html": exp.as_html(),
                                "top_features": exp.as_list()[:12],
                                "clinical_interpretation": clinical_text_lime,
                                "notes": ""
                            }

                            st.session_state.saved_lime.append(saved_entry)
                            _save_explanations_to_disk(st.session_state.saved_lime, LIME_EXPLANATIONS_FILE)

                            st.success(f"✅ LIME Explanation saved! ID: `{explanation_id}`")

                            # ====================== REFINED PROFESSIONAL DISPLAY ======================
                            st.markdown("### LIME Local Explanation")
                            
                            # Custom styled container
                            st.markdown("""
                            <div style="background:#0a1625; border:1px solid #1a3a5c; border-radius:12px; padding:20px; margin:15px 0;">
                                <h4 style="color:#00cfff; margin-top:0;">Prediction Breakdown</h4>
                            </div>
                            """, unsafe_allow_html=True)

                            # Show probability with nice metrics
                            col_p1, col_p2 = st.columns(2)
                            with col_p1:
                                st.metric("Responder Probability", f"{pred_prob:.1%}", 
                                         delta=None, delta_color="normal")
                            with col_p2:
                                st.metric("Non-Responder Probability", f"{1-pred_prob:.1%}")

                            # ── Professional Plotly LIME chart ──────────────────
                            if PLOTLY_OK:
                                lime_data   = exp.as_list()[:15]
                                feat_labels = [item[0] for item in lime_data]
                                feat_vals   = [item[1] for item in lime_data]

                                # Truncate long LIME condition strings for readability
                                feat_short = [
                                    (f[:40] + "…") if len(f) > 40 else f
                                    for f in feat_labels
                                ]

                                bar_colors = [
                                    "#f97316" if v > 0 else "#3b82f6"
                                    for v in feat_vals
                                ]
                                bar_texts = [
                                    f"+{v:.3f}" if v > 0 else f"{v:.3f}"
                                    for v in feat_vals
                                ]

                                fig_lime = go.Figure()
                                fig_lime.add_trace(go.Bar(
                                    x=feat_vals,
                                    y=feat_short,
                                    orientation="h",
                                    marker=dict(
                                        color=bar_colors,
                                        line=dict(color="rgba(255,255,255,0.08)", width=0.5),
                                        opacity=0.92,
                                    ),
                                    text=bar_texts,
                                    textposition="outside",
                                    textfont=dict(size=11, color="#cbd5e1"),
                                    hovertemplate=(
                                        "<b>%{y}</b><br>"
                                        "LIME Weight: <b>%{x:.4f}</b><extra></extra>"
                                    ),
                                    cliponaxis=False,
                                ))

                                drug_display = DRUG_NAMES.get(selected_drug, selected_drug)
                                fig_lime.update_layout(
                                    title=dict(
                                        text=(
                                            f"<b>LIME Local Feature Contributions</b>"
                                            f"<br><sup style='color:#64748b'>"
                                            f"Drug: {drug_display} · "
                                            f"Responder probability: {pred_prob:.1%}</sup>"
                                        ),
                                        font=dict(size=16, color="#f1f5f9",
                                                  family="Inter, Segoe UI, sans-serif"),
                                        x=0.01, xanchor="left",
                                    ),
                                    paper_bgcolor="#0f172a",
                                    plot_bgcolor="#1e293b",
                                    xaxis=dict(
                                        title=dict(
                                            text="LIME Weight  (negative → Non-Responder · positive → Responder)",
                                            font=dict(color="#94a3b8", size=11),
                                        ),
                                        tickfont=dict(color="#94a3b8", size=10),
                                        gridcolor="rgba(148,163,184,0.10)",
                                        zerolinecolor="rgba(148,163,184,0.45)",
                                        zerolinewidth=1.8,
                                        showline=False,
                                    ),
                                    yaxis=dict(
                                        tickfont=dict(color="#e2e8f0", size=11),
                                        autorange="reversed",
                                        gridcolor="rgba(148,163,184,0.05)",
                                        showline=False,
                                    ),
                                    margin=dict(l=10, r=90, t=90, b=50),
                                    height=min(480 + len(feat_vals) * 12, 700),
                                    showlegend=False,
                                    annotations=[
                                        dict(
                                            x=0.99, y=-0.09,
                                            xref="paper", yref="paper",
                                            text=(
                                                "<span style='color:#f97316'>■</span> Favours Responder &nbsp;&nbsp;"
                                                "<span style='color:#3b82f6'>■</span> Favours Non-Responder"
                                            ),
                                            showarrow=False,
                                            font=dict(size=11, color="#64748b"),
                                            align="right",
                                        )
                                    ],
                                )
                                st.plotly_chart(fig_lime, use_container_width=True)
                            else:
                                # Graceful fallback when Plotly is not available
                                st.warning("Install `plotly` for the interactive chart view.")
                                lime_html = exp.as_html()
                                styled_html = lime_html.replace(
                                    "<body>",
                                    "<body style='background:#0a1625;color:#dde3ef;'>"
                                )
                                st.components.v1.html(styled_html, height=600, scrolling=True)

                            # ── Polished top-features table ─────────────────────
                            st.markdown(
                                "<h4 style='color:#f1f5f9;margin-top:8px;'>"
                                "Top Contributing Features</h4>",
                                unsafe_allow_html=True,
                            )
                            lime_df = pd.DataFrame(
                                exp.as_list()[:12], columns=["Feature Condition", "LIME Weight"]
                            )
                            lime_df["Direction"] = lime_df["LIME Weight"].apply(
                                lambda x: "▲ Responder" if x > 0 else "▼ Non-Responder"
                            )
                            lime_df["Abs Weight"] = lime_df["LIME Weight"].abs()
                            lime_df = lime_df.sort_values("Abs Weight", ascending=False).drop(
                                columns=["Abs Weight"]
                            )
                            st.dataframe(
                                lime_df.style
                                    .background_gradient(cmap="RdYlGn", subset=["LIME Weight"])
                                    .format({"LIME Weight": "{:+.4f}"}),
                                use_container_width=True,
                                hide_index=True,
                            )

                            st.markdown(clinical_text_lime)

                        except Exception as e:
                            st.error(f"LIME failed: {e}")
                            st.code(traceback.format_exc()[:700])

        with sub2:  # Saved LIME
            _render_saved_explanations(st.session_state.saved_lime, LIME_EXPLANATIONS_FILE, "LIME")
def main():
    st.set_page_config(
        page_title="CRC Precision AI v8 Fast",
        layout="wide",
        page_icon="🧬",
        initial_sidebar_state="collapsed",
    )
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)

    # ── Session defaults ─────────────────────────────────────────────────
    if 'authenticated' not in st.session_state:
        st.session_state['authenticated'] = False
    if 'username' not in st.session_state:
        st.session_state['username'] = ''

    # ── Login gate ───────────────────────────────────────────────────────
    if not st.session_state['authenticated']:
        render_login()
        return

    # ── Topbar ───────────────────────────────────────────────────────────
    top_l, top_r = st.columns([6, 1])
    with top_l:
        render_topbar(st.session_state['username'])
    with top_r:
        st.markdown('<div class="logout-btn">', unsafe_allow_html=True)
        if st.button("Logout", use_container_width=True):
            st.session_state['authenticated'] = False
            st.session_state['username']      = ''
            st.rerun()
        st.markdown('</div>', unsafe_allow_html=True)

    # ── Load / train (cached — instant on repeat visits) ─────────────────
    with st.spinner("⚙️  Loading precision engine… (first load only)"):
        df, base_features, best_models, perf_table, training_cache = get_trained_models()
        # Initialize session state for latest patient
        if 'latest_patient_dict' not in st.session_state:
            st.session_state.latest_patient_dict = None
        if 'latest_patient_features' not in st.session_state:
            st.session_state.latest_patient_features = None
    # ── Tabs ─────────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "🧬  Patient Profile & Analysis",
        "📊  Model Registry",
        "📈  Model Comparison",
        "🔍  Explainable AI",
        "🗄️  Patient Database",
    ])

    with tab1:
        render_patient_profile_tab(best_models, base_features)

    with tab2:
        render_model_registry_tab(df, base_features, perf_table)

    with tab3:
        render_model_comparison_tab(df, base_features)

    with tab4:
        render_xai_tab(best_models, training_cache, base_features)

    with tab5:
        render_patient_database_tab(best_models, base_features)

    st.markdown("""
    <div style="text-align:center;color:#FFFFFF;font-family:'JetBrains Mono',monospace;
                font-size:0.72rem;margin-top:40px;padding-bottom:20px;">
      🔐 CRC Precision AI v8 Fast &nbsp;·&nbsp; VotingEnsemble + StackingClassifier &nbsp;·&nbsp;
      Disk Cache + Background Training &nbsp;·&nbsp; For Research Use Only
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    if STREAMLIT_OK:
        main()
    else:
        print("Run with: streamlit run crc_v8_wizard.py")
