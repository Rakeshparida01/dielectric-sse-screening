#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
02_model_screening.py
=====================
Model training and validation, six-model comparison, four-stage screening of
the candidate pool, and applicability-domain analysis.

    python 02_model_screening.py train      # final XGBoost models + random and formula-grouped CV + halide hold-out
    python 02_model_screening.py compare    # six algorithms x {Magpie, Magpie+Voronoi} (5-fold CV)
    python 02_model_screening.py screen     # toxic -> band gap -> E_hull -> predicted kappa_ionic; top-15
    python 02_model_screening.py domain     # PCA distance + leverage for the top-15
    python 02_model_screening.py all

    --quick          tiny, fast run to test the installation (numbers are NOT meaningful)
    --base-dir       working directory (default: $BATTERY_ML_DIR or ./battery_ml)
    --priority-file  CSV with a material_id column: the compounds chosen for DFPT among the
                     candidates (see priority_15.csv). Without it the top-15 by predicted
                     kappa_ionic are written to top15_for_dft.csv.

Inputs  (data/):   mp_features.csv, pool_features_with_meta.csv
Outputs (models/): model_ionic.joblib, model_elec.joblib, scaler.joblib, feature_names.json
        (results/): cv_results.csv, model_comparison.csv, screening_log.txt,
                    candidates_all.csv, top15_for_dft.csv, applicability_domain.csv,
                    holdout_ids.csv, train_ids.csv, run_info.json

Design (as in the paper)
------------------------
* targets are modelled as y = ln(1 + kappa); R^2 is computed on the log scale,
  MAE on the original scale (after exp(y) - 1)
* 15 % of the halide compounds are withheld (random seed 42) as an independent
  hold-out test set before any model development
* halide compounds get a sample weight of 3.0, all others 1.0
* StandardScaler is fitted once on the model-development set (no effect on
  tree models, required for Ridge and SVR)
* no hyper-parameter tuning; random seed 42 everywhere
"""

import os
import ast
import sys
import json
import copy
import time
import argparse
import platform
import warnings

import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import KFold, GroupKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_absolute_error
from sklearn.decomposition import PCA
from sklearn.ensemble import (RandomForestRegressor, ExtraTreesRegressor,
                              GradientBoostingRegressor)
from sklearn.linear_model import Ridge
from sklearn.svm import SVR
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
SEED = 42
CV_FOLDS = 5
HALIDE_WEIGHT = 3.0
HALIDE_ELEMENTS = {"F", "Cl", "Br", "I"}
HOLDOUT_FRACTION = 0.15                 # of the halide compounds
LOG_K_IONIC_CAP = 5.0                   # removes kappa_ionic > 147 (25 compounds)
LOG_K_ELEC_CAP = 4.5

# screening thresholds
BAND_GAP_MIN = 3.0                      # eV
EHULL_MAX = 0.1                         # eV/atom
K_IONIC_MIN = 30.0
TOP_N = 15
# note: arsenic is removed here (it was not removed from the training data)
TOXIC = {"Pb", "Hg", "Tl", "Cd", "As", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
         "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr"}

XGB_PARAMS = dict(n_estimators=500, max_depth=6, learning_rate=0.05,
                  subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                  gamma=0.1, reg_alpha=0.1, reg_lambda=1.0, tree_method="hist",
                  random_state=SEED, n_jobs=-1, verbosity=0)

META_COLS = ["material_id", "formula", "elements", "crystal_system",
             "space_group_number", "structure_json", "nelements"]
TARGET_COLS = ["k_electronic", "k_ionic", "k_total", "log_k_electronic",
               "log_k_ionic", "band_gap", "energy_above_hull",
               "formation_energy_per_atom", "volume", "density", "nsites", "n"]

TARGETS = {"ionic": "log_k_ionic", "elec": "log_k_electronic"}
TARGET_LABEL = {"ionic": "κ_ionic", "elec": "κ_elec"}   # labels used by the ablation figure

P = {}


def set_base(base, quick=False):
    P["base"] = base
    for name in ("data", "models", "results"):
        P[name] = os.path.join(base, name)
        os.makedirs(P[name], exist_ok=True)
    P["train_feat"] = os.path.join(P["data"], "mp_features.csv")
    P["pool_meta"] = os.path.join(P["data"], "pool_features_with_meta.csv")
    P["feature_names"] = os.path.join(P["models"], "feature_names.json")
    P["quick"] = quick


set_base(os.environ.get("BATTERY_ML_DIR", os.path.join(os.getcwd(), "battery_ml")))


# ----------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------
def parse_elements(ef):
    if isinstance(ef, str):
        try:
            return set(ast.literal_eval(ef))
        except Exception:
            return {e.strip(" '\"") for e in ef.strip("[]").split(",")}
    return set(ef)


def has_halide(ef):
    return bool(HALIDE_ELEMENTS & parse_elements(ef))


def feature_columns(df):
    if os.path.isfile(P["feature_names"]):
        with open(P["feature_names"]) as f:
            cols = [c for c in json.load(f) if c in df.columns]
        return cols
    exclude = set(META_COLS + TARGET_COLS)
    return [c for c in df.columns if c not in exclude]


def xgb_params():
    p = dict(XGB_PARAMS)
    if P["quick"]:
        p["n_estimators"] = 40
    return p


def fit_weighted(model, X, y, w):
    try:
        model.fit(X, y, sample_weight=w)
    except TypeError:
        model.fit(X, y)


def load_dataset():
    """Return (all capped compounds, model-development set, halide hold-out set, feature columns)."""
    feat = pd.read_csv(P["train_feat"])
    cols = feature_columns(feat)
    valid = (feat["log_k_ionic"].notna() & feat["log_k_electronic"].notna()
             & feat[cols].notna().all(axis=1)
             & (feat["log_k_ionic"] <= LOG_K_IONIC_CAP)
             & (feat["log_k_electronic"] <= LOG_K_ELEC_CAP))
    df = feat[valid].reset_index(drop=True)
    df["is_halide"] = df["elements"].apply(has_halide)
    hal = df[df["is_halide"]].reset_index(drop=True)
    non = df[~df["is_halide"]].reset_index(drop=True)
    # first output of train_test_split = the 15 % hold-out (test_size = 85 % -> halide training part)
    holdout, hal_train = train_test_split(hal, test_size=1 - HOLDOUT_FRACTION,
                                          random_state=SEED)
    train = pd.concat([non, hal_train], ignore_index=True)
    if P["quick"]:
        train = train.sample(n=min(600, len(train)), random_state=SEED).reset_index(drop=True)
    print(f"  compounds after outlier cap : {len(df):,}")
    print(f"  model-development set       : {len(train):,}  (halides: {int(train['is_halide'].sum()):,})")
    print(f"  halide hold-out             : {len(holdout):,}")
    return df, train, holdout, cols


def weights_for(frame):
    return np.where(frame["is_halide"].values, HALIDE_WEIGHT, 1.0).astype(np.float32)


def cv_scores(model, X, y, w, splitter, groups=None):
    oof = np.zeros(len(y))
    fold_r2 = []
    for tr, va in splitter.split(X, y, groups):
        m = copy.deepcopy(model)
        fit_weighted(m, X[tr], y[tr], w[tr])
        p = m.predict(X[va])
        oof[va] = p
        fold_r2.append(r2_score(y[va], p))
    return dict(r2=float(np.mean(fold_r2)), r2_std=float(np.std(fold_r2)),
                r2_oof=float(r2_score(y, oof)),
                mae=float(mean_absolute_error(np.expm1(y), np.expm1(oof))))


def run_info():
    import sklearn
    info = dict(python=platform.python_version(), numpy=np.__version__,
                pandas=pd.__version__, scikit_learn=sklearn.__version__,
                xgboost=__import__("xgboost").__version__, seed=SEED,
                quick_mode=P["quick"], xgb_params=xgb_params())
    with open(os.path.join(P["results"], "run_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    return info


# ----------------------------------------------------------------------------
# train: final models, random CV, formula-grouped CV, hold-out evaluation
# ----------------------------------------------------------------------------
def step_train():
    print("== train ==")
    info = run_info()
    print(f"  xgboost {info['xgboost']}, scikit-learn {info['scikit_learn']}, seed {SEED}")
    df, train, holdout, cols = load_dataset()

    scaler = StandardScaler().fit(train[cols].values.astype(np.float32))
    X = scaler.transform(train[cols].values.astype(np.float32)).astype(np.float32)
    Xh = scaler.transform(holdout[cols].values.astype(np.float32)).astype(np.float32)
    w = weights_for(train)
    groups = train["formula"].values

    rows = []
    for tkey, col in TARGETS.items():
        y, yh = train[col].values.astype(np.float32), holdout[col].values.astype(np.float32)
        model = XGBRegressor(**xgb_params())
        rnd = cv_scores(model, X, y, w, KFold(CV_FOLDS, shuffle=True, random_state=SEED))
        grp = cv_scores(model, X, y, w, GroupKFold(CV_FOLDS), groups)
        final = copy.deepcopy(model)
        fit_weighted(final, X, y, w)
        ph = final.predict(Xh)
        joblib.dump(final, os.path.join(P["models"], f"model_{tkey}.joblib"))
        final.save_model(os.path.join(P["models"], f"model_{tkey}.json"))   # portable across XGBoost versions
        for split, s in (("random 5-fold", rnd), ("grouped by formula", grp)):
            rows.append(dict(target=TARGET_LABEL[tkey], split=split, r2_fold_mean=s["r2"],
                             r2_fold_std=s["r2_std"], r2_oof=s["r2_oof"], mae_oof=s["mae"]))
        rows.append(dict(target=TARGET_LABEL[tkey], split="halide hold-out (n=%d)" % len(holdout),
                         r2_fold_mean=float(r2_score(yh, ph)), r2_fold_std=np.nan,
                         r2_oof=np.nan,
                         mae_oof=float(mean_absolute_error(np.expm1(yh), np.expm1(ph)))))

    joblib.dump(scaler, os.path.join(P["models"], "scaler.joblib"))
    with open(P["feature_names"], "w") as f:
        json.dump(cols, f, indent=2)
    train[["material_id", "formula", "is_halide"]].to_csv(os.path.join(P["results"], "train_ids.csv"), index=False)
    holdout[["material_id", "formula"]].to_csv(os.path.join(P["results"], "holdout_ids.csv"), index=False)
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(P["results"], "cv_results.csv"), index=False)
    pd.set_option("display.width", 160)
    print("\n" + res.round(4).to_string(index=False))
    return res


# ----------------------------------------------------------------------------
# compare: six algorithms x two feature sets
# ----------------------------------------------------------------------------
def comparison_models():
    # settings of the other five models as used for the six-model comparison and parity plots
    return {
        "XGBoost": XGBRegressor(**xgb_params()),
        "Extra Trees": ExtraTreesRegressor(n_estimators=40 if P["quick"] else 300,
                                           min_samples_leaf=2, n_jobs=-1, random_state=SEED),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=30 if P["quick"] else 200,
                                                       max_depth=5, learning_rate=0.05,
                                                       subsample=0.8, random_state=SEED),
        "Random Forest": RandomForestRegressor(n_estimators=40 if P["quick"] else 300,
                                               min_samples_leaf=2, n_jobs=-1, random_state=SEED),
        "SVR": SVR(kernel="rbf", C=10.0, gamma="scale", epsilon=0.1),
        "Ridge": Ridge(alpha=1.0),
    }


def step_compare():
    print("== compare ==")
    run_info()
    df, train, holdout, cols = load_dataset()
    scaler = StandardScaler().fit(train[cols].values.astype(np.float32))
    X_all = scaler.transform(train[cols].values.astype(np.float32)).astype(np.float32)
    w = weights_for(train)
    magpie_idx = [i for i, c in enumerate(cols) if c.startswith("MagpieData")]
    sets = {"Magpie": magpie_idx, "Magpie+Voronoi": list(range(len(cols)))}
    print(f"  Magpie-only: {len(magpie_idx)} features, Magpie+Voronoi: {len(cols)} features")

    rows = []
    for mname, model in comparison_models().items():
        for fname, idx in sets.items():
            for tkey, col in TARGETS.items():
                y = train[col].values.astype(np.float32)
                s = cv_scores(model, X_all[:, idx], y, w,
                              KFold(CV_FOLDS, shuffle=True, random_state=SEED))
                rows.append(dict(model=mname, features=fname, target=TARGET_LABEL[tkey],
                                 r2=s["r2"], r2_std=s["r2_std"], r2_oof=s["r2_oof"], mae=s["mae"]))
                print(f"  {mname:<18} {fname:<15} {TARGET_LABEL[tkey]:<8} "
                      f"R2 = {s['r2']:.3f} +/- {s['r2_std']:.3f}   MAE = {s['mae']:.2f}")
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(P["results"], "model_comparison.csv"), index=False)
    return res


# ----------------------------------------------------------------------------
# screen: four sequential filters on the candidate pool
# ----------------------------------------------------------------------------
def load_models():
    scaler = joblib.load(os.path.join(P["models"], "scaler.joblib"))
    m_ion = joblib.load(os.path.join(P["models"], "model_ionic.joblib"))
    m_el = joblib.load(os.path.join(P["models"], "model_elec.joblib"))
    with open(P["feature_names"]) as f:
        cols = json.load(f)
    return scaler, m_ion, m_el, cols


def pool_matrix(pool, cols):
    cols = [c for c in cols if c in pool.columns]
    X = pool[cols].values.astype(np.float32)
    mu = np.nanmean(X, axis=0)
    bad = ~np.isfinite(X)
    if bad.any():
        X[bad] = np.take(mu, np.where(bad)[1])
    return X, cols


def step_screen():
    print("== screen ==")
    scaler, m_ion, m_el, cols = load_models()
    pool = pd.read_csv(P["pool_meta"])
    X, cols = pool_matrix(pool, cols)
    Xs = scaler.transform(X).astype(np.float32)
    pool["pred_k_ionic"] = np.expm1(m_ion.predict(Xs)).round(2)
    pool["pred_k_elec"] = np.expm1(m_el.predict(Xs)).round(2)
    pool["pred_k_total"] = (pool["pred_k_ionic"] + pool["pred_k_elec"]).round(2)

    log = []

    def say(msg):
        print(msg)
        log.append(msg)

    n0 = len(pool)
    say(f"Starting pool (featurized)       : {n0:>8,}")
    d1 = pool[~pool["elements"].apply(lambda e: bool(parse_elements(e) & TOXIC))].reset_index(drop=True)
    say(f"After toxic/radioactive filter   : {len(d1):>8,}   (removed {n0 - len(d1):,})")
    d2 = d1[d1["band_gap"] >= BAND_GAP_MIN].reset_index(drop=True)
    say(f"After band gap >= {BAND_GAP_MIN} eV        : {len(d2):>8,}   (removed {len(d1) - len(d2):,})")
    d3 = d2[d2["energy_above_hull"] <= EHULL_MAX].reset_index(drop=True)
    say(f"After E_hull <= {EHULL_MAX} eV/atom       : {len(d3):>8,}   (removed {len(d2) - len(d3):,})")
    d4 = d3[d3["pred_k_ionic"] >= K_IONIC_MIN].reset_index(drop=True)
    say(f"After predicted kappa_ionic >= {K_IONIC_MIN:g}: {len(d4):>8,}   (removed {len(d3) - len(d4):,})")
    say(f"Reduction factor                 : {n0 / max(len(d4), 1):.0f}x")

    d4 = d4.sort_values("pred_k_ionic", ascending=False).reset_index(drop=True)
    d4.insert(0, "rank", range(1, len(d4) + 1))
    top = d4.head(TOP_N)
    if P.get("priority"):
        ids = pd.read_csv(P["priority"])["material_id"].tolist()
        missing = [i for i in ids if i not in set(d4["material_id"])]
        if missing:
            say(f"WARNING: priority compounds not among the candidates: {missing}")
        top = d4[d4["material_id"].isin(ids)]
        say(f"\nPriority targets for DFPT ({len(top)}), read from {os.path.basename(P['priority'])}:")
    else:
        say(f"\nTop {TOP_N} by predicted kappa_ionic:")
    for _, r in top.iterrows():
        say(f"  #{int(r['rank']):<3} {str(r['formula']):<22} kappa_ionic={r['pred_k_ionic']:.1f} "
            f"kappa_elec={r['pred_k_elec']:.1f} Eg={r['band_gap']:.2f} eV "
            f"E_hull={r['energy_above_hull']:.3f}")
    d4.to_csv(os.path.join(P["results"], "candidates_all.csv"), index=False)
    top.to_csv(os.path.join(P["results"], "top15_for_dft.csv"), index=False)
    with open(os.path.join(P["results"], "screening_log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log))
    return d4


# ----------------------------------------------------------------------------
# domain: applicability domain (PCA distance + leverage)
# ----------------------------------------------------------------------------
def step_domain():
    print("== domain ==")
    scaler, _, _, cols = load_models()
    df, _, _, _ = load_dataset_all()
    cols = [c for c in cols if c in df.columns]
    X_tr = scaler.transform(df[cols].values.astype(np.float32)).astype(np.float32)
    pool = pd.read_csv(P["pool_meta"])
    top = pd.read_csv(os.path.join(P["results"], "top15_for_dft.csv"))
    merged = top[["material_id"]].merge(pool[["material_id"] + cols], on="material_id", how="left")
    X_top = merged[cols].values.astype(np.float32)
    X_top = np.where(np.isfinite(X_top), X_top, 0.0)
    X_top = scaler.transform(X_top).astype(np.float32)

    pca = PCA(n_components=2, random_state=SEED).fit(X_tr)
    Z_tr, Z_top = pca.transform(X_tr), pca.transform(X_top)
    centroid = Z_tr.mean(axis=0)
    d_tr = np.linalg.norm(Z_tr - centroid, axis=1)
    d_top = np.linalg.norm(Z_top - centroid, axis=1)
    d95 = float(np.percentile(d_tr, 95))

    n, p = X_tr.shape
    h_star = 3 * p / n
    inv = np.linalg.pinv(X_tr.T @ X_tr)
    h_top = np.einsum("ij,jk,ik->i", X_top, inv, X_top)

    out = top[[c for c in ("rank", "formula", "material_id", "pred_k_ionic", "band_gap",
                           "energy_above_hull") if c in top.columns]].copy()
    out["pca_dist"] = d_top.round(4)
    out["leverage"] = h_top.round(6)
    out["d95"] = round(d95, 4)
    out["h_star"] = round(h_star, 6)
    out["in_domain"] = (d_top <= d95) & (h_top <= h_star)
    out.to_csv(os.path.join(P["results"], "applicability_domain.csv"), index=False)
    print(f"  PC1/PC2 explained variance: {pca.explained_variance_ratio_[0] * 100:.1f} % / "
          f"{pca.explained_variance_ratio_[1] * 100:.1f} %;  d95 = {d95:.3f};  "
          f"h* = {h_star:.5f} (n = {n}, p = {p})")
    print(f"  in domain: {int(out['in_domain'].sum())}/{len(out)}")
    print(out.to_string(index=False))
    return out


def load_dataset_all():
    """All outlier-capped compounds (used for the applicability domain, as in the paper)."""
    return load_dataset()


# ----------------------------------------------------------------------------
STEPS = {"train": step_train, "compare": step_compare,
         "screen": step_screen, "domain": step_domain}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=list(STEPS) + ["all"])
    ap.add_argument("--base-dir")
    ap.add_argument("--quick", action="store_true", help="fast smoke test (meaningless numbers)")
    ap.add_argument("--priority-file", help="CSV with the material_ids chosen for DFPT")
    a = ap.parse_args()
    set_base(a.base_dir or P["base"], quick=a.quick)
    P["priority"] = a.priority_file
    print(f"Working directory: {P['base']}  (quick={a.quick})")
    t0 = time.time()
    for s in (STEPS if a.step == "all" else [a.step]):
        STEPS[s]()
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min")
