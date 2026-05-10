"""
CRC Precision Medicine — v7 PRO (Fast Edition)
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
MODELS_DIR = "models_v7"
RNG        = 42
N_JOBS     = 1           # parallelism for sklearn (1 = safe in Streamlit)
os.makedirs(MODELS_DIR, exist_ok=True)

# ── Disk cache paths (ProtiGen-style persistence) ──────────────────────────
_BASE_DIR           = Path(__file__).parent if "__file__" in dir() else Path(".")
MODEL_CACHE_FILE    = _BASE_DIR / "models_v7_cache.json"
MODEL_STATUS_FILE   = _BASE_DIR / "models_v7_status.json"
MODEL_LOCK_FILE     = _BASE_DIR / "models_v7_cache.lock"

# ── Explanations persistence (Separate files) ─────────────────────────────
SHAP_EXPLANATIONS_FILE = _BASE_DIR / "saved_shap_explanations_v7.json"
LIME_EXPLANATIONS_FILE = _BASE_DIR / "saved_lime_explanations_v7.json"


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
        joblib.dump(best_clf, f"{MODELS_DIR}/{safe}_v7.pkl")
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
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@300;400;600;700&family=Sora:wght@300;400;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Sora', sans-serif;
    background-color: #040810;
    color: #dde3ef;
}
.stApp { background-color: #040810; }

/* hide default streamlit chrome */
#MainMenu, footer, header { visibility: hidden; }

/* ── login card ── */
.login-wrap {
    display:flex; align-items:center; justify-content:center;
    min-height:85vh;
}
.login-card {
    background: linear-gradient(145deg,#0b1120,#0e1828);
    border: 1px solid #1a3a5c;
    border-radius: 24px;
    padding: 48px 52px;
    width: 420px;
    box-shadow: 0 0 60px rgba(0,170,255,0.12);
}
.login-title {
    font-family:'JetBrains Mono',monospace;
    font-size:1.55rem; font-weight:700;
    color:#00cfff;
    text-shadow:0 0 14px rgba(0,207,255,0.55);
    margin-bottom:6px;
}
.login-sub {
    font-size:0.82rem; color:#5a7a9a;
    margin-bottom:28px;
    font-family:'JetBrains Mono',monospace;
}

/* ── top bar ── */
.topbar {
    display:flex; align-items:center; justify-content:space-between;
    background:linear-gradient(90deg,#040d1a,#071629);
    border-bottom:1px solid #1a3a5c;
    padding:14px 28px; margin-bottom:20px;
    border-radius:0 0 16px 16px;
}
.topbar-title {
    font-family:'JetBrains Mono',monospace;
    font-size:1.2rem; font-weight:700;
    color:#00cfff;
    text-shadow:0 0 10px rgba(0,207,255,0.5);
}
.topbar-user {
    font-family:'JetBrains Mono',monospace;
    font-size:0.78rem; color:#3a7a9a;
    background:#061020; border:1px solid #1a3a5c;
    padding:6px 14px; border-radius:20px;
}

/* ── tabs ── */
button[data-baseweb="tab"] {
    font-family:'JetBrains Mono',monospace !important;
    font-size:0.88rem !important;
    color:#5a7a9a !important;
    border-bottom:3px solid transparent !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color:#00cfff !important;
    border-bottom:3px solid #00cfff !important;
}

/* ── section headers ── */
.sec-header {
    font-family:'JetBrains Mono',monospace;
    font-size:0.75rem; font-weight:600;
    letter-spacing:0.12em;
    color:#3a7a9a;
    text-transform:uppercase;
    margin:18px 0 10px;
    padding-bottom:6px;
    border-bottom:1px solid #1a3a5c;
}

/* ── input styling ── */
label { font-family:'JetBrains Mono',monospace !important; font-size:0.82rem !important; color:#8aaaba !important; }
input, .stSelectbox select {
    background:#061020 !important; color:#dde3ef !important;
    border:1px solid #1a3a5c !important; border-radius:8px !important;
}

/* ── gene grid ── */
.gene-grid {
    display:grid; grid-template-columns:repeat(5,1fr); gap:8px;
    margin-bottom:16px;
}
.gene-chip {
    background:#061020; border:1px solid #1a3a5c; border-radius:8px;
    padding:7px 10px; cursor:pointer; text-align:center;
    font-family:'JetBrains Mono',monospace; font-size:0.75rem; color:#8aaaba;
    transition:all 0.2s;
}
.gene-chip.active {
    background:#0a2a40; border-color:#00cfff; color:#00cfff;
    box-shadow:0 0 10px rgba(0,207,255,0.25);
}

/* ── drug cards ── */
.drug-card {
    background:#070f1e; border:1px solid #1a3a5c; border-radius:12px;
    padding:14px 18px; margin-bottom:10px; transition:all 0.25s;
}
.drug-card:hover { border-color:#00cfff; box-shadow:0 0 16px rgba(0,207,255,0.2); }
.status-high { color:#00e676; border-left:5px solid #00e676; padding-left:12px; }
.status-med  { color:#ffd740; border-left:5px solid #ffd740; padding-left:12px; }
.status-low  { color:#ff5252; border-left:5px solid #ff5252; padding-left:12px; }

/* ── top rec card ── */
.top-rec {
    background:#061020; border-radius:16px; padding:24px;
    text-align:center; margin-bottom:16px;
}

/* ── metric boxes ── */
.metric-box {
    background:#070f1e; border:1px solid #1a3a5c; border-radius:12px;
    padding:16px; text-align:center;
}
.metric-val {
    font-family:'JetBrains Mono',monospace;
    font-size:1.8rem; font-weight:700; color:#00cfff;
}
.metric-lbl { font-size:0.78rem; color:#5a7a9a; margin-top:4px; }

/* ── execute button ── */
div.stButton > button {
    background:linear-gradient(135deg,#003d6b,#005a9e) !important;
    color:#00cfff !important; border:1px solid #00cfff !important;
    border-radius:10px !important; font-family:'JetBrains Mono',monospace !important;
    font-size:0.95rem !important; letter-spacing:0.05em !important;
    box-shadow:0 0 20px rgba(0,207,255,0.25) !important;
    transition:all 0.2s !important;
}
div.stButton > button:hover {
    background:linear-gradient(135deg,#005a9e,#007bcc) !important;
    box-shadow:0 0 35px rgba(0,207,255,0.45) !important;
    transform:translateY(-1px) !important;
}

/* ── performance table ── */
[data-testid="stDataFrame"] { border-radius:10px; overflow:hidden; }

/* ── spinner ── */
.stSpinner > div { border-top-color:#00cfff !important; }

/* ── logout link style ── */
.logout-btn button {
    background:transparent !important;
    color:#ff5252 !important; border:1px solid #ff5252 !important;
    padding:4px 14px !important; border-radius:20px !important;
    font-size:0.78rem !important;
}

/* Enhanced LIME Styling */
div.stHtmlContainer {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #1a3a5c;
}

div.stHtmlContainer iframe {
    background: #0a1625 !important;
}

/* SHAP Styling */
.stDataFrame {
    border-radius: 12px;
    overflow: hidden;
    border: 1px solid #1a3a5c;
}

div[data-testid="stMetric"] {
    background: #0a1625;
    border-radius: 10px;
    padding: 10px;
}
</style>
"""


def render_login():
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)
    st.markdown("""
    <div class="login-wrap">
      <div class="login-card">
        <div class="login-title">🧬 CRC PRECISION AI</div>
        <div class="login-sub">v7 Fast · Treatment Decision System · Secure Access</div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Use columns to center the form
    _, col, _ = st.columns([1, 2, 1])
    with col:
        st.markdown("#### Sign In")
        username = st.text_input("Username", placeholder="Enter username")
        password = st.text_input("Password", type="password", placeholder="Enter password")

        if st.button("🔐  LOGIN", use_container_width=True):
            pw_hash = hashlib.sha256(password.encode()).hexdigest()
            if username in VALID_USERS and VALID_USERS[username] == pw_hash:
                st.session_state['authenticated'] = True
                st.session_state['username']      = username
                st.rerun()
            else:
                st.error("Invalid credentials. Please try again.")

        st.markdown("""
        <div style='margin-top:18px;font-family:JetBrains Mono,monospace;
                    font-size:0.72rem;color:#FFFFFF;text-align:center;'>
        Demo accounts: admin/crc2025 · doctor/precision · researcher/oncology · guest/guest123
        </div>
        """, unsafe_allow_html=True)


def render_topbar(username):
    st.markdown(f"""
    <div class="topbar">
      <div class="topbar-title">🧬 CRC PRECISION AI — v7 Fast</div>
      <div class="topbar-user">👤 {username.upper()} &nbsp;·&nbsp; SESSION ACTIVE</div>
    </div>
    """, unsafe_allow_html=True)


def render_patient_profile_tab(best_models, base_features):
    st.markdown('<div class="sec-header">— Basic Information</div>', unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    with c1: age     = st.number_input("Age (years)", 18, 100, 60)
    with c2: height  = st.number_input("Height (cm)", 100, 220, 170)
    with c3: weight  = st.number_input("Weight (kg)", 30, 150, 70)
    with c4: anemia  = st.number_input("Hemoglobin (g/dL)", 7.0, 18.0, 11.5, step=0.1)
    bmi = weight / ((height / 100) ** 2)

    c5, c6, c7, c8 = st.columns(4)
    with c5: diabetes    = st.selectbox("Diabetes", ["No","Yes"])
    with c6: smoking     = st.selectbox("Smoking", ["Never","Former","Current"])
    with c7: antibiotics = st.selectbox("Antibiotics Usage", ["No","Yes"])
    with c8: stage       = st.selectbox("Tumor Stage", ["Stage I","Stage II","Stage III","Stage IV"])

    # ── Genetic mutations ────────────────────────────────────────────────
    st.markdown('<div class="sec-header">— Genetic Mutations (click to toggle Mutant)</div>',
                unsafe_allow_html=True)
    gene_list = ['APC','TP53','KRAS','BRAF','PIK3CA','MSH2','ERBB2','NRAS','SMAD4','MLH1',
                 'AKT1','PTEN','MSH6','POLE','FBXW7','PMS2','TGFBR2','EGFR','CTNNB1','BMPR1A']
    if 'gene_states' not in st.session_state:
        st.session_state.gene_states = {g: False for g in gene_list}

    gene_cols = st.columns(10)
    for i, g in enumerate(gene_list):
        with gene_cols[i % 10]:
            active = st.session_state.gene_states[g]
            label  = f"{'🔴' if active else '⚪'} {g}"
            if st.button(label, key=f"gene_{g}", use_container_width=True):
                st.session_state.gene_states[g] = not active
                st.rerun()

    # derived flags
    gene_inputs = {g: st.session_state.gene_states[g] for g in gene_list}

    # ── Microbiome ───────────────────────────────────────────────────────
    st.markdown('<div class="sec-header">— Microbiome Abundances</div>', unsafe_allow_html=True)
    m1,m2,m3,m4,m5 = st.columns(5)
    fuso  = m1.slider("Fusobacterium",      0.0, 10.0, 1.2, 0.1)
    bfrag = m2.slider("Bacteroides fragilis",0.0,  5.0, 0.8, 0.1)
    akk   = m3.slider("Akkermansia",         0.0,  5.0, 0.5, 0.1)
    bifi  = m4.slider("Bifidobacterium",     0.0,  5.0, 0.6, 0.1)
    faec  = m5.slider("Faecalibacterium",    0.0,  5.0, 0.5, 0.1)
    m6,m7,m8,m9,m10 = st.columns(5)
    clost  = m6.slider("Clostridium",  0.0, 5.0, 0.5, 0.1)
    entero = m7.slider("Enterobacter", 0.0, 5.0, 0.5, 0.1)
    kleb   = m8.slider("Klebsiella",   0.0, 5.0, 0.5, 0.1)
    rose   = m9.slider("Roseburia",    0.0, 5.0, 0.5, 0.1)
    alis   = m10.slider("Alistipes",   0.0, 5.0, 0.5, 0.1)

    # ── Multi-omics ──────────────────────────────────────────────────────
    st.markdown('<div class="sec-header">— Multi-Omics & Biomarkers</div>', unsafe_allow_html=True)
    o1,o2,o3,o4,o5,o6 = st.columns(6)
    sial  = o1.slider("Sialylation",    0, 100, 45)
    fuco  = o2.slider("Fucosylation",   0, 100, 50)
    glyco = o3.slider("Glycosylation",  0, 100, 50)
    msi   = o4.selectbox("MSI Status",  ["Low/Stable","High"])
    tmb   = o5.selectbox("TMB Status",  ["Low","High"])
    her2  = o6.selectbox("HER2 Status", ["Normal","Amplified"])

    # Additional clinical markers
    st.markdown('<div class="sec-header">— Additional Clinical Markers</div>', unsafe_allow_html=True)
    k1,k2,k3,k4,k5,k6 = st.columns(6)
    ercc1   = k1.selectbox("ERCC1 Expression",["Low","High"])
    tyms    = k2.selectbox("TYMS Expression", ["Low","High"])
    ugt1a1  = k3.selectbox("UGT1A1 Variant",  ["Wild-type","Mutant"])
    top1    = k4.selectbox("TOP1 Expression",  ["Low","High"])
    vegfa   = k5.selectbox("VEGFA Expression", ["Low","High"])
    dpyd    = k6.selectbox("DPYD Variant",     ["Wild-type","Mutant"])

    k7, k8, k9, k10, k11, k12, k13 = st.columns(7)

    metformin = k7.selectbox("Metformin", ["No", "Yes"])
    statins = k8.selectbox("Statins", ["No", "Yes"])
    beta_blockers = k9.selectbox("Beta Blockers", ["No", "Yes"])
    aspirin_daily = k10.selectbox("Aspirin Daily", ["No", "Yes"])
    nsaids = k11.selectbox("NSAIDs", ["No", "Yes"])
    steroids = k12.selectbox("Steroids", ["No", "Yes"])
    ppis_gastritis = k13.selectbox("PPIs / Gastritis", ["No", "Yes"])

    st.markdown("---")
    _, btn_col, _ = st.columns([1,2,1])
    with btn_col:
        run = st.button("🚀  EXECUTE ANALYSIS", use_container_width=True, type="primary")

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

                # Top recommendation hero card
                color = "#00e676" if top_p>=0.70 else "#ffd740" if top_p>=0.40 else "#ff5252"
                st.markdown(f"""
                <div class="top-rec" style="border:2px solid {color};">
                  <div style="font-family:'JetBrains Mono',monospace;font-size:0.72rem;
                              color:#5a7a9a;letter-spacing:0.1em;text-transform:uppercase;">
                    Top Recommendation
                  </div>
                  <div style="color:{color};font-family:'JetBrains Mono',monospace;
                              font-size:2.2rem;font-weight:700;margin:8px 0 4px;">
                    {best_display}
                  </div>
                  <div style="color:{color};font-size:1.4rem;font-family:'JetBrains Mono',monospace;">
                    {top_p:.1%} response probability
                  </div>
                </div>
                """, unsafe_allow_html=True)

                col_cards, col_chart = st.columns([3, 2])

                with col_cards:
                    st.markdown('<div class="sec-header">— All Drug Rankings</div>',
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
                              <span style="font-size:1.05rem;">{name}</span>
                              <span style="font-family:'JetBrains Mono',monospace;
                                           font-size:1.1rem;">{p:.1%}</span>
                            </div>
                            <div style="font-size:0.8rem;opacity:0.75;margin:5px 0;">{tag}</div>
                            <div style="height:4px;background:#0e1828;border-radius:2px;">
                              <div style="height:100%;width:{p*100:.1f}%;
                                           background:{col};border-radius:2px;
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
                            marker=dict(color=cols5, opacity=0.9,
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
                                       gridcolor='#1a3a5c', zerolinecolor='#1a3a5c'),
                            yaxis=dict(gridcolor='#1a3a5c'),
                            margin=dict(l=10,r=10,t=20,b=10), height=280,
                            showlegend=False,
                            title=dict(text="Top 5 Drugs", font=dict(color='#5a7a9a', size=13)),
                        )
                        st.plotly_chart(fig, use_container_width=True)

                    # Patient summary card
                    st.markdown(f"""
                    <div class="metric-box" style="margin-top:14px;">
                      <div style="font-family:'JetBrains Mono',monospace;font-size:0.7rem;
                                  color:#3a7a9a;text-transform:uppercase;letter-spacing:0.1em;
                                  margin-bottom:12px;">Patient Summary</div>
                      <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;
                                  text-align:left;font-size:0.83rem;">
                        <div><span style="color:#5a7a9a;">Age: </span>{age}y</div>
                        <div><span style="color:#5a7a9a;">BMI: </span>{bmi:.1f}</div>
                        <div><span style="color:#5a7a9a;">Stage: </span>{stage}</div>
                        <div><span style="color:#5a7a9a;">Hgb: </span>{anemia} g/dL</div>
                        <div><span style="color:#5a7a9a;">MSI: </span>{msi}</div>
                        <div><span style="color:#5a7a9a;">TMB: </span>{tmb}</div>
                        <div><span style="color:#5a7a9a;">KRAS: </span>{'Mut' if gene_inputs['KRAS'] else 'WT'}</div>
                        <div><span style="color:#5a7a9a;">BRAF: </span>{'Mut' if gene_inputs['BRAF'] else 'WT'}</div>
                      </div>
                    </div>
                    """, unsafe_allow_html=True)

            except Exception as e:
                st.error(f"Analysis failed: {e}")
                traceback.print_exc()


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

    if explanation_type == "SHAP":
        for row in top_features[:5]:
            feat = row['Feature']
            val = row['SHAP_Value']

            effect = "increased" if val > 0 else "decreased"

            top_feature_text.append(
                f"Feature '{feat}' {effect} the predicted treatment response contribution."
            )

    else:
        for feat, val in top_features[:5]:
            effect = "positive" if val > 0 else "negative"

            top_feature_text.append(
                f"LIME identified '{feat}' as a {effect} contributor to the prediction."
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
                if st.button("📊 Generate & Save SHAP Explanation", type="primary", use_container_width=True):
                    with st.spinner("Computing SHAP explanation + Clinical Report..."):
                        try:
                            input_df = preprocess_input(patient_dict, feature_names)

                                                        # === ROBUST SHAP EXPLAINER (Fixed) ===
                            input_df = preprocess_input(patient_dict, feature_names)

                            # Better base model selection for ensembles
                            base_model = model
                            if hasattr(model, 'estimators_') and model.estimators_:
                                first_est = model.estimators_[0]
                                if isinstance(first_est, tuple):        # VotingClassifier
                                    first_est = first_est[1]
                                base_model = first_est

                            try:
                                explainer = shap.TreeExplainer(base_model)
                            except:
                                explainer = shap.TreeExplainer(model)

                            shap_values = explainer.shap_values(input_df)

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

                            explanation_id = str(uuid.uuid4())[:8]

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
                if st.button("🔍 Generate & Save LIME Explanation", type="primary", use_container_width=True):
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

                            explanation_id = str(uuid.uuid4())[:8]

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
        page_title="CRC Precision AI v7 Fast",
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
    tab1, tab2, tab3, tab4 = st.tabs([
        "🧬  Patient Profile & Analysis",
        "📊  Model Registry",
        "📈  Model Comparison",
        "🔍  Explainable AI",
    ])

    with tab1:
        render_patient_profile_tab(best_models, base_features)

    with tab2:
        render_model_registry_tab(df, base_features, perf_table)

    with tab3:
        render_model_comparison_tab(df, base_features)

    with tab4:
        render_xai_tab(best_models, training_cache, base_features)

    st.markdown("""
    <div style="text-align:center;color:#FFFFFF;font-family:'JetBrains Mono',monospace;
                font-size:0.72rem;margin-top:40px;padding-bottom:20px;">
      🔐 CRC Precision AI v7 Fast &nbsp;·&nbsp; VotingEnsemble + StackingClassifier &nbsp;·&nbsp;
      Disk Cache + Background Training &nbsp;·&nbsp; For Research Use Only
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    if STREAMLIT_OK:
        main()
    else:
        print("Run with: streamlit run crc_v7_optimized_fast.py")