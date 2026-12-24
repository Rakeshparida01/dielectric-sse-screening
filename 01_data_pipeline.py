#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
01_data_pipeline.py
===================
Data collection, cleaning, candidate-pool construction and featurization for
the machine-learning screening of high-dielectric solid-state-electrolyte
candidates (Materials Project).

Steps (run in this order, or use "all"):

    python 01_data_pipeline.py pull        # Materials Project dielectric data -> mp_dielectric_raw.xlsx
    python 01_data_pipeline.py clean       # 11 filters                         -> mp_dielectric_clean.xlsx
    python 01_data_pipeline.py pool        # candidate pool (no dielectric data) -> mp_prediction_pool.xlsx
    python 01_data_pipeline.py featurize   # Magpie + Voronoi features           -> mp_features.csv, pool_features*.csv
    python 01_data_pipeline.py all

Configuration (environment variables, nothing is hard-coded):
    MP_API_KEY       your Materials Project API key (needed for "pull" and "pool")
    BATTERY_ML_DIR   working directory holding data/ and models/ (default: ./battery_ml)
    or use  --base-dir PATH

NEVER write the API key into this file or commit it to GitHub.

Notes on reproducibility
------------------------
* The Materials Project database changes between releases. Record the database
  version and the query date printed by the "pull" step.
* Toxic-element lists differ on purpose between stages, to reproduce the study:
    - training-data cleaning ("clean")  : TOXIC_TRAINING (does NOT contain As)
    - pool download ("pool")            : TOXIC_POOL     (does NOT contain As)
    - screening (02_model_screening.py) : also removes As (2,114 pool entries)
"""

import os
import sys
import ast
import json
import time
import argparse
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------
P = {}


def set_base(base):
    P["base"] = base
    P["data"] = os.path.join(base, "data")
    P["models"] = os.path.join(base, "models")
    P["raw"] = os.path.join(P["data"], "mp_dielectric_raw.xlsx")
    P["clean"] = os.path.join(P["data"], "mp_dielectric_clean.xlsx")
    P["pool"] = os.path.join(P["data"], "mp_prediction_pool.xlsx")
    P["train_feat"] = os.path.join(P["data"], "mp_features.csv")
    P["pool_feat"] = os.path.join(P["data"], "pool_features.csv")
    P["pool_meta"] = os.path.join(P["data"], "pool_features_with_meta.csv")
    P["feature_names"] = os.path.join(P["models"], "feature_names.json")
    for d in (P["data"], P["models"]):
        os.makedirs(d, exist_ok=True)


set_base(os.environ.get("BATTERY_ML_DIR", os.path.join(os.getcwd(), "battery_ml")))


def get_api_key():
    key = os.environ.get("MP_API_KEY", "").strip()
    if not key:
        sys.exit("MP_API_KEY is not set. Export it as an environment variable "
                 "(never put the key in the code).")
    return key


GAS_ELEMENTS = {"H", "He", "N", "O", "F", "Ne", "Cl", "Ar", "Kr", "Xe", "Rn"}

TOXIC_TRAINING = {
    "Hg", "Pb", "Tl", "Cd", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa",
    "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf",
}
TOXIC_POOL = {
    "Pb", "Hg", "Tl", "Cd", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th", "Pa",
    "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm", "Md", "No", "Lr",
}

# columns that are never used as model features
META_COLS = ["material_id", "formula", "elements", "crystal_system",
             "space_group_number", "structure_json", "nelements"]
TARGET_COLS = ["k_electronic", "k_ionic", "k_total", "log_k_electronic",
               "log_k_ionic", "band_gap", "energy_above_hull",
               "formation_energy_per_atom", "volume", "density", "nsites", "n"]
NAN_THRESHOLD = 0.20          # drop feature columns with > 20 % NaN
N_JOBS = os.cpu_count() or 1  # matminer needs a positive integer


def parse_elements(x):
    if isinstance(x, str):
        try:
            return list(ast.literal_eval(x))
        except Exception:
            return [e.strip(" '\"") for e in x.strip("[]").split(",")]
    return list(x)


# ----------------------------------------------------------------------------
# Step 1 - pull dielectric data from the Materials Project
# ----------------------------------------------------------------------------
def step_pull():
    import numpy as np
    from mp_api.client import MPRester
    api_key = get_api_key()

    print("Query 1 - dielectric endpoint ...")
    with MPRester(api_key) as mpr:
        diel_docs = mpr.materials.dielectric.search(
            fields=["material_id", "formula_pretty", "e_electronic", "e_ionic",
                    "e_total", "n", "symmetry", "elements", "nsites", "volume"])
    print(f"  Retrieved {len(diel_docs)} entries  <-- report this number")
    ids = [d.material_id for d in diel_docs]

    print("Query 2 - summary endpoint (structures, band gap, stability) ...")
    lookup, batch = {}, 1000
    for i in range(0, len(ids), batch):
        with MPRester(api_key) as mpr:
            docs = mpr.materials.summary.search(
                material_ids=ids[i:i + batch],
                fields=["material_id", "structure", "band_gap", "density",
                        "energy_above_hull", "formation_energy_per_atom"])
        for d in docs:
            try:
                sj = d.structure.to_json() if d.structure is not None else None
            except Exception:
                sj = None
            lookup[d.material_id] = {
                "structure_json": sj,
                "band_gap": d.band_gap or 0.0,
                "density": d.density,
                "energy_above_hull": d.energy_above_hull or 0.0,
                "formation_energy_per_atom": d.formation_energy_per_atom,
            }

    records, reasons = [], {"none_value": 0, "unphysical": 0,
                            "no_structure": 0, "other": 0}
    for doc in diel_docs:
        try:
            if doc.e_electronic is None or doc.e_ionic is None or doc.e_total is None:
                reasons["none_value"] += 1
                continue
            k_e, k_i, k_t = float(doc.e_electronic), float(doc.e_ionic), float(doc.e_total)
            if k_i > 1000 or k_e < 1.0:
                reasons["unphysical"] += 1
                continue
            summ = lookup.get(doc.material_id, {})
            if summ.get("structure_json") is None:
                reasons["no_structure"] += 1
                continue
            sym = doc.symmetry
            cs = None
            if sym is not None and sym.crystal_system is not None:
                cs = getattr(sym.crystal_system, "value", str(sym.crystal_system))
            records.append({
                "material_id": doc.material_id,
                "formula": doc.formula_pretty,
                "k_electronic": k_e, "k_ionic": k_i, "k_total": k_t,
                "n": float(doc.n) if doc.n else None,
                "band_gap": summ.get("band_gap", 0.0),
                "density": summ.get("density"),
                "energy_above_hull": summ.get("energy_above_hull", 0.0),
                "formation_energy_per_atom": summ.get("formation_energy_per_atom"),
                "space_group_number": sym.number if sym else None,
                "crystal_system": cs,
                "nsites": doc.nsites, "volume": doc.volume,
                "elements": [str(e) for e in doc.elements],
                "structure_json": summ["structure_json"],
            })
        except Exception:
            reasons["other"] += 1
    print(f"  Parsed {len(records)} valid entries; skipped: {reasons}")

    df = pd.DataFrame(records)
    df = df.dropna(subset=["structure_json", "k_ionic", "k_electronic"])
    df = df[(df["k_ionic"] > 0) & (df["k_electronic"] >= 1.0)].reset_index(drop=True)
    df["log_k_electronic"] = np.log1p(df["k_electronic"])
    df["log_k_ionic"] = np.log1p(df["k_ionic"])
    print(f"  Entries saved (the 'initial dataset'): {len(df)}")

    with pd.ExcelWriter(P["raw"], engine="openpyxl") as w:
        df.drop(columns=["structure_json"]).to_excel(w, sheet_name="dielectric_data", index=False)
        df[["material_id", "structure_json"]].to_excel(w, sheet_name="structures", index=False)
    print(f"  Saved -> {P['raw']}")


# ----------------------------------------------------------------------------
# Step 2 - clean the dielectric data (11 filters + filter report)
# ----------------------------------------------------------------------------
def step_clean():
    df = pd.read_excel(P["raw"], sheet_name="dielectric_data")
    df["elements_list"] = df["elements"].apply(parse_elements)
    n0 = len(df)
    report = []

    def apply(frame, label, removed):
        n = int(removed.sum())
        report.append((label, n))
        print(f"  [{n:>4} removed]  {label}")
        return frame[~removed].copy()

    print(f"Loaded {n0} entries\n-- applying filters --")
    df = apply(df, "Single-element compounds (H2, N2, S, Si, etc.)",
               df["elements_list"].apply(len) == 1)
    df = apply(df, "Compounds containing only gas-phase elements",
               df["elements_list"].apply(lambda el: all(e in GAS_ELEMENTS for e in el)))
    df = apply(df, "Toxic or radioactive elements (Hg, Pb, Tl, Cd, etc.)",
               df["elements_list"].apply(lambda el: any(e in TOXIC_TRAINING for e in el)))
    df = apply(df, "Metals (band_gap = 0 eV)", df["band_gap"] == 0.0)
    df = apply(df, "Near-metallic (band_gap < 0.5 eV)", df["band_gap"] < 0.5)
    df = apply(df, "No ionic contribution (k_ionic < 0.5)", df["k_ionic"] < 0.5)
    df = apply(df, "k_electronic outliers > 100 (near-metallic/DFT artifact)",
               df["k_electronic"] > 100)
    df = apply(df, "k_ionic > 500 (ferroelectric instability)", df["k_ionic"] > 500)
    df = apply(df, "Gas/molecular (density < 0.5 g/cm³)", df["density"] < 0.5)
    df = apply(df, "Elemental references (formation energy ≈ 0)",
               df["formation_energy_per_atom"].abs() < 0.01)
    df = apply(df, "Thermodynamically unstable (e_above_hull > 0.5 eV/atom)",
               df["energy_above_hull"] > 0.5)
    df = apply(df, "Too few atoms per cell (nsites < 3)", df["nsites"] < 3)

    df["log_k_electronic"] = np.log1p(df["k_electronic"])
    df["log_k_ionic"] = np.log1p(df["k_ionic"])
    print(f"\nOriginal {n0} -> clean {len(df)} (removed {n0 - len(df)})")

    struct = pd.read_excel(P["raw"], sheet_name="structures")
    struct = struct[struct["material_id"].isin(df["material_id"])]
    highk = df[(df["k_ionic"] > 30) & (df["band_gap"] > 3.0)].sort_values("k_ionic", ascending=False)
    rep = pd.DataFrame(report, columns=["Filter applied", "Entries removed"])
    rep.loc[len(rep)] = ["TOTAL removed", sum(r[1] for r in report)]
    rep.loc[len(rep)] = ["Remaining clean entries", len(df)]

    with pd.ExcelWriter(P["clean"], engine="openpyxl") as w:
        df.drop(columns=["elements_list"]).to_excel(w, sheet_name="dielectric_clean", index=False)
        struct.to_excel(w, sheet_name="structures_clean", index=False)
        highk.drop(columns=["elements_list"]).to_excel(w, sheet_name="high_k_candidates", index=False)
        rep.to_excel(w, sheet_name="filter_report", index=False)
    print(f"Saved -> {P['clean']}")
    return df


# ----------------------------------------------------------------------------
# Step 3 - candidate pool (MP compounds without dielectric data)
# ----------------------------------------------------------------------------
def step_pool():
    from mp_api.client import MPRester
    api_key = get_api_key()

    train_ids = set(pd.read_excel(P["raw"], sheet_name="dielectric_data")["material_id"])
    print(f"Training-set IDs to exclude: {len(train_ids)}")
    print("Fetching all MP compounds (about 15-25 minutes) ...")
    with MPRester(api_key) as mpr:
        docs = mpr.materials.summary.search(
            fields=["material_id", "formula_pretty", "structure", "band_gap",
                    "density", "symmetry", "elements", "nsites", "volume",
                    "energy_above_hull", "formation_energy_per_atom"])
    print(f"  Total MP compounds fetched: {len(docs)}")

    records, skipped = [], 0
    for doc in docs:
        try:
            if doc.material_id in train_ids:
                skipped += 1
                continue
            elems = [str(e) for e in doc.elements]
            if any(e in TOXIC_POOL for e in elems):
                skipped += 1
                continue
            if (doc.band_gap or 0) == 0:
                skipped += 1
                continue
            if (doc.energy_above_hull or 0) > 0.5:
                skipped += 1
                continue
            try:
                sj = doc.structure.to_json()
            except Exception:
                skipped += 1
                continue
            sym = doc.symmetry
            cs = sym.crystal_system if sym else None
            records.append({
                "material_id": doc.material_id, "formula": doc.formula_pretty,
                "band_gap": doc.band_gap or 0.0, "density": doc.density,
                "energy_above_hull": doc.energy_above_hull or 0.0,
                "formation_energy_per_atom": doc.formation_energy_per_atom,
                "space_group_number": sym.number if sym else None,
                "crystal_system": (cs.value if hasattr(cs, "value") else str(cs)) if cs else None,
                "nsites": doc.nsites, "volume": doc.volume,
                "elements": str(elems), "nelements": len(elems),
                "structure_json": sj,
            })
        except Exception:
            skipped += 1
    df = pd.DataFrame(records)
    print(f"  Parsed {len(df)}, skipped {skipped}")

    # second-stage clean-up of the pool
    print(f"  Before clean-up: {len(df)}")
    df = df[df["band_gap"] >= 0.5]
    df = df[df["elements"].apply(lambda x: len(parse_elements(x))) >= 2]
    df = df[df["nsites"] >= 3].reset_index(drop=True)
    print(f"  After clean-up : {len(df)}  (pool retrieved for featurization)")

    with pd.ExcelWriter(P["pool"], engine="openpyxl") as w:
        df.drop(columns=["structure_json"]).to_excel(w, sheet_name="prediction_pool", index=False)
        df[["material_id", "structure_json"]].to_excel(w, sheet_name="structures", index=False)
    print(f"Saved -> {P['pool']}")


# ----------------------------------------------------------------------------
# Step 4 - featurization (Magpie 132 + Voronoi 30 = 162 features)
# ----------------------------------------------------------------------------
def _featurize(df, featurizers, name):
    from pymatgen.core import Structure, Composition
    from tqdm import tqdm
    from sklearn.impute import SimpleImputer

    print(f"\n=== Featurizing {name} ({len(df):,} compounds) ===")
    t0 = time.time()
    df = df.copy()
    df["composition_obj"] = df["formula"].apply(Composition)
    featurizers["magpie"].set_n_jobs(N_JOBS)
    df = featurizers["magpie"].featurize_dataframe(
        df, col_id="composition_obj", ignore_errors=True, return_errors=False)
    df = df.drop(columns=["composition_obj"])

    structs = []
    for s in tqdm(df["structure_json"], desc="  parsing structures"):
        try:
            structs.append(Structure.from_str(s, fmt="json"))
        except Exception:
            structs.append(None)
    df["structure_obj"] = structs
    n_before = len(df)
    df = df[df["structure_obj"].notna()].copy()
    if n_before != len(df):
        print(f"  {n_before - len(df)} compounds dropped: structure parse failed")

    for key in ("density", "symmetry", "voronoi"):
        print(f"  applying {key} ...")
        featurizers[key].set_n_jobs(N_JOBS)
        df = featurizers[key].featurize_dataframe(
            df, col_id="structure_obj", ignore_errors=True, return_errors=False)
    df = df.drop(columns=["structure_obj"])

    exclude = set(META_COLS + TARGET_COLS)
    cols = [c for c in df.columns if c not in exclude]
    nan_frac = df[cols].isna().mean()
    feat_cols = [c for c in cols if nan_frac[c] < NAN_THRESHOLD]
    df[feat_cols] = SimpleImputer(strategy="median").fit_transform(df[feat_cols])
    n_before = len(df)
    df = df.dropna(subset=feat_cols).reset_index(drop=True)
    if n_before != len(df):
        print(f"  rows after final NaN drop: {n_before:,} -> {len(df):,}")
    print(f"  {len(feat_cols)} features, {len(df):,} compounds, {(time.time() - t0) / 60:.1f} min")
    return df, feat_cols


def step_featurize():
    from matminer.featurizers.composition import ElementProperty
    from matminer.featurizers.structure import (DensityFeatures,
                                                GlobalSymmetryFeatures,
                                                SiteStatsFingerprint)
    from matminer.featurizers.site import VoronoiFingerprint

    featurizers = {
        "magpie": ElementProperty.from_preset("magpie"),            # 132 composition features
        "density": DensityFeatures(),
        "symmetry": GlobalSymmetryFeatures(),
        "voronoi": SiteStatsFingerprint(VoronoiFingerprint(), stats=["mean"]),
    }

    tr = pd.read_excel(P["clean"], sheet_name="dielectric_clean").merge(
        pd.read_excel(P["clean"], sheet_name="structures_clean"), on="material_id", how="left")
    pool = pd.read_excel(P["pool"], sheet_name="prediction_pool").merge(
        pd.read_excel(P["pool"], sheet_name="structures"), on="material_id", how="left")
    pool_meta_cols = ["material_id", "formula", "band_gap", "density",
                      "energy_above_hull", "formation_energy_per_atom",
                      "space_group_number", "crystal_system", "nsites",
                      "volume", "elements", "nelements"]
    pool_meta = pool[pool_meta_cols].copy()

    tr_feat, tr_cols = _featurize(tr, featurizers, "training set")
    pool_feat, _ = _featurize(pool, featurizers, "candidate pool")

    # the pool must share the training feature space exactly
    for c in tr_cols:
        if c not in pool_feat.columns:
            pool_feat[c] = 0.0
    pool_feat = pool_feat[tr_cols + ["material_id", "formula"]]

    with open(P["feature_names"], "w") as f:
        json.dump(tr_cols, f, indent=2)
    tr_feat.to_csv(P["train_feat"], index=False)
    pool_feat.to_csv(P["pool_feat"], index=False)
    pool_feat.merge(pool_meta.drop(columns=["formula"]), on="material_id", how="left") \
        .to_csv(P["pool_meta"], index=False)
    print(f"\nSaved {P['train_feat']}, {P['pool_feat']}, {P['pool_meta']}, {P['feature_names']}")
    print(f"Training: {len(tr_feat):,} x {len(tr_cols)}   Pool: {len(pool_feat):,} x {len(tr_cols)}")


# ----------------------------------------------------------------------------
STEPS = {"pull": step_pull, "clean": step_clean, "pool": step_pool,
         "featurize": step_featurize}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=list(STEPS) + ["all"])
    ap.add_argument("--base-dir", help="working directory (default: $BATTERY_ML_DIR or ./battery_ml)")
    a = ap.parse_args()
    if a.base_dir:
        set_base(a.base_dir)
    print(f"Working directory: {P['base']}")
    for s in (STEPS if a.step == "all" else [a.step]):
        STEPS[s]()
