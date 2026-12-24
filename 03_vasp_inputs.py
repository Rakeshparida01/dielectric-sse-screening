#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
03_vasp_inputs.py
=================
Generate VASP input files (relaxation + DFPT dielectric calculation) for the
compounds selected for first-principles validation.

    python 03_vasp_inputs.py [--base-dir PATH] [--candidates results/top15_for_dft.csv]

For every compound in the candidate table a folder
    vasp_inputs/<rank>_<formula>_<material_id>/
is written with POSCAR, INCAR (relaxation), INCAR_DFPT, KPOINTS, POTCAR_spec,
run.sh (SLURM) and metadata.json, plus submission_summary.csv and
potcar_checklist.txt.

Structures are read from the local pool workbook (data/mp_prediction_pool.xlsx,
sheet "structures"). If a structure is missing and MP_API_KEY is set, it is
fetched from the Materials Project. The API key is NEVER stored in this file.

IMPORTANT - POTCAR files are licensed by VASP and are not distributed. Assemble
them yourself from POTCAR_spec. The mapping below lists the PAW potentials used
here; elements missing from the mapping are flagged "CHECK MANUALLY" (add the
potential you actually used, e.g. for Bi).

Settings written by the templates (PBE, VASP 6.3.2):
    relaxation : ENCUT 520 eV, EDIFF 1e-6, EDIFFG -0.01 eV/A, ISIF 3, Gaussian smearing 0.05 eV
    DFPT       : EDIFF 1e-8, IBRION 8, LEPSILON = .TRUE.
    k-points   : Gamma-centred, automatic density of 1000 k-points per reciprocal atom
    spin       : not spin-polarised (ISPIN not set)
Check that these templates match the calculations you actually ran on the cluster.
"""

import os
import ast
import sys
import json
import argparse
import warnings

import pandas as pd

warnings.filterwarnings("ignore")

BASE_DIR = os.environ.get("BATTERY_ML_DIR", os.path.join(os.getcwd(), "battery_ml"))
ENCODING = "utf-8"

INCAR_RELAX = """# Step 1: Ionic Relaxation
# Formula: {formula}
ISTART  = 0
ICHARG  = 2

# Electronic
ENCUT   = 520
PREC    = Accurate
EDIFF   = 1E-6
NELM    = 100
ALGO    = Fast
ISMEAR  = 0
SIGMA   = 0.05

# Ionic
NSW     = 100
IBRION  = 2
ISIF    = 3
EDIFFG  = -0.01

# Output
LWAVE   = .FALSE.
LCHARG  = .FALSE.
NCORE   = 4
"""

INCAR_DFPT = """# Step 2: DFPT Dielectric
# Formula: {formula}
ISTART  = 1
ICHARG  = 1

# Electronic
ENCUT   = 520
PREC    = Accurate
EDIFF   = 1E-8
NELM    = 100
ALGO    = Normal
ISMEAR  = 0
SIGMA   = 0.05

# DFPT settings
NSW     = 1
IBRION  = 8
LEPSILON = .TRUE.
LPEAD   = .FALSE.

# Output
LWAVE   = .TRUE.
LCHARG  = .TRUE.
NCORE   = 4
"""

KPOINTS_DEFAULT = """Automatic
0
Gamma
  4  4  4
  0  0  0
"""

SLURM_TEMPLATE = """#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=32
#SBATCH --time=24:00:00
#SBATCH --partition=normal
#SBATCH --output=vasp_%j.out
#SBATCH --error=vasp_%j.err

module load vasp/6.3.2

echo "Starting relaxation: {formula}"
mpirun vasp_std > relax.log 2>&1

if grep -q "reached required accuracy" relax.log; then
    echo "Relaxation converged. Starting DFPT..."
    cp CONTCAR POSCAR
    cp INCAR_DFPT INCAR
    mpirun vasp_std > dfpt.log 2>&1
    echo "DFPT complete."
else
    echo "WARNING: Relaxation may not have converged. Check relax.log"
fi

echo "Job finished: {formula}"
"""

PAW_MAPPING = {
    "Li": "Li_sv", "Na": "Na_pv", "K": "K_sv", "Rb": "Rb_sv", "Cs": "Cs_sv",
    "Mg": "Mg", "Ca": "Ca_sv", "Sr": "Sr_sv", "Ba": "Ba_sv",
    "Sc": "Sc_sv", "Y": "Y_sv", "La": "La",
    "Ti": "Ti_pv", "Zr": "Zr_sv", "Hf": "Hf_pv",
    "V": "V_pv", "Nb": "Nb_pv", "Ta": "Ta_pv",
    "Cr": "Cr_pv", "Mo": "Mo_pv", "W": "W_pv",
    "Mn": "Mn_pv", "Fe": "Fe_pv", "Co": "Co", "Ni": "Ni", "Cu": "Cu", "Zn": "Zn",
    "Al": "Al", "Ga": "Ga_d", "In": "In_d", "Si": "Si", "Ge": "Ge_d", "Sn": "Sn_d",
    "N": "N", "P": "P", "O": "O", "S": "S", "Se": "Se",
    "F": "F", "Cl": "Cl", "Br": "Br", "I": "I", "H": "H",
    # rare earths: 4f electrons in the core (the "_3" potentials)
    "Ce": "Ce", "Pr": "Pr_3", "Nd": "Nd_3", "Sm": "Sm_3", "Eu": "Eu_2",
    "Gd": "Gd_3", "Tb": "Tb_3", "Dy": "Dy_3", "Ho": "Ho_3", "Er": "Er_3",
    "Tm": "Tm_3", "Yb": "Yb_2", "Lu": "Lu_3",
    # add the potential you used for any other element (e.g. Bi) here
}


def _write(path, content):
    with open(path, "w", encoding=ENCODING) as f:
        f.write(content)


def load_structures(pool_xlsx):
    """material_id -> structure_json from the local pool workbook (no API needed)."""
    if not os.path.isfile(pool_xlsx):
        return {}
    df = pd.read_excel(pool_xlsx, sheet_name="structures")
    return dict(zip(df["material_id"], df["structure_json"]))


def fetch_structure_mp(material_id):
    key = os.environ.get("MP_API_KEY", "").strip()
    if not key:
        return None
    try:
        from mp_api.client import MPRester
        with MPRester(key) as mpr:
            return mpr.get_structure_by_material_id(material_id)
    except Exception as exc:
        print(f"    MP fetch failed: {exc}")
        return None


def make_kpoints(structure, kppa=1000):
    try:
        from pymatgen.io.vasp.inputs import Kpoints
        return str(Kpoints.automatic_density(structure, kppa=kppa))
    except Exception:
        return KPOINTS_DEFAULT


def make_potcar_spec(elements):
    lines = ["# POTCAR specification (PBE PAW potentials, e.g. potpaw_PBE.54)",
             "# Concatenate the POTCARs in the element order of the POSCAR:",
             "#   cat $VASP_PP/<pot1>/POTCAR $VASP_PP/<pot2>/POTCAR ... > POTCAR", "",
             "# Required PAW potentials (POSCAR element order):"]
    for el in elements:
        lines.append(f"  {el:<4} ->  {PAW_MAPPING.get(el, el + '  <- CHECK MANUALLY')}")
    return "\n".join(lines) + "\n"


def write_one(row, structure, out_dir):
    from pymatgen.io.vasp.inputs import Poscar
    os.makedirs(out_dir, exist_ok=True)
    formula, mid = str(row.get("formula", "unknown")), str(row.get("material_id", "unknown"))
    elements = [str(e) for e in structure.composition.elements]
    _write(os.path.join(out_dir, "POSCAR"), str(Poscar(structure, comment=f"{formula} {mid}")))
    _write(os.path.join(out_dir, "INCAR"), INCAR_RELAX.format(formula=formula))
    _write(os.path.join(out_dir, "INCAR_DFPT"), INCAR_DFPT.format(formula=formula))
    _write(os.path.join(out_dir, "KPOINTS"), make_kpoints(structure))
    _write(os.path.join(out_dir, "POTCAR_spec"), make_potcar_spec(elements))
    _write(os.path.join(out_dir, "run.sh"),
           SLURM_TEMPLATE.format(job_name=f"{formula[:8]}_{mid}", formula=formula))
    meta = {"material_id": mid, "formula": formula,
            "rank": int(row.get("rank", 0)),
            "pred_k_ionic": float(row.get("pred_k_ionic", 0)),
            "pred_k_elec": float(row.get("pred_k_elec", 0)),
            "band_gap": float(row.get("band_gap", 0)),
            "energy_above_hull": float(row.get("energy_above_hull", 0)),
            "elements": elements, "n_atoms": len(structure)}
    _write(os.path.join(out_dir, "metadata.json"), json.dumps(meta, indent=2))
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-dir", default=BASE_DIR)
    ap.add_argument("--candidates", help="CSV with the compounds to prepare "
                    "(default: <base>/results/top15_for_dft.csv)")
    a = ap.parse_args()

    from pymatgen.core import Structure
    cand = a.candidates or os.path.join(a.base_dir, "results", "top15_for_dft.csv")
    out_root = os.path.join(a.base_dir, "vasp_inputs")
    os.makedirs(out_root, exist_ok=True)
    df = pd.read_csv(cand)
    structs = load_structures(os.path.join(a.base_dir, "data", "mp_prediction_pool.xlsx"))
    print(f"{len(df)} compounds from {cand}")

    all_meta = []
    for _, row in df.iterrows():
        mid, formula = str(row["material_id"]), str(row["formula"])
        structure = None
        if isinstance(structs.get(mid), str):
            structure = Structure.from_str(structs[mid], fmt="json")
        if structure is None:
            structure = fetch_structure_mp(mid)
        if structure is None:
            print(f"  {formula} ({mid}): no structure available - skipped")
            continue
        rank = int(row.get("rank", len(all_meta) + 1))
        safe = f"{rank:02d}_{formula}_{mid}".replace("(", "").replace(")", "").replace(" ", "_").replace("/", "-")
        all_meta.append(write_one(row, structure, os.path.join(out_root, safe)))
        print(f"  [{rank:02d}] {formula:<18} {mid}   {len(structure)} atoms")

    pd.DataFrame(all_meta).to_csv(os.path.join(out_root, "submission_summary.csv"), index=False)
    elements = sorted({e for m in all_meta for e in m["elements"]})
    lines = ["# POTCAR checklist", "# Unique elements and PAW potentials used:", ""]
    lines += [f"  {el:<4} ->  {PAW_MAPPING.get(el, el + '  <- CHECK MANUALLY')}" for el in elements]
    _write(os.path.join(out_root, "potcar_checklist.txt"), "\n".join(lines) + "\n")
    print(f"\nWrote {len(all_meta)} folders to {out_root}")
    missing = [e for e in elements if e not in PAW_MAPPING]
    if missing:
        print(f"WARNING: no PAW potential defined for {missing} - add it to PAW_MAPPING")


if __name__ == "__main__":
    main()
