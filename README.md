# High-dielectric solid-state-electrolyte screening (XGBoost + DFPT)

Code accompanying the manuscript (title, authors and DOI to be added after acceptance).
Three scripts reproduce the pipeline from Materials Project data to DFPT inputs.

| Script | Purpose |
|---|---|
| `01_data_pipeline.py` | `pull` MP dielectric data -> `clean` (filters, filter report) -> `pool` (prediction pool) -> `featurize` (132 Magpie + 30 Voronoi features) |
| `02_model_screening.py` | `train` (random CV, formula-grouped CV, halide hold-out), `compare` (six models), `screen` (toxicity -> band gap -> E_hull -> predicted kappa_ionic), `domain` (applicability domain) |
| `03_vasp_inputs.py` | VASP relaxation + DFPT inputs (POSCAR, INCAR, INCAR_DFPT, KPOINTS, POTCAR_spec, SLURM script) for the selected compounds |

## Setup
```bash
pip install -r requirements.txt
export BATTERY_ML_DIR=/path/to/workdir        # data/ and results/ live here (or use --base-dir)
export MP_API_KEY=<your Materials Project key> # only needed for `pull` / `pool`; never commit it
```

## Run order
```bash
python 01_data_pipeline.py all
python 02_model_screening.py all                         # add --priority-file priority_15.csv to select the 15 DFPT targets
python 03_vasp_inputs.py                                  # reads results/top15_for_dft.csv
```
`python 02_model_screening.py all --quick` is a fast smoke test (numbers are not meaningful).

## Reproducibility notes
* Random seed 42 throughout; XGBoost settings are listed at the top of `02_model_screening.py`.
* Materials Project data change between releases. Record the database version and query date
  (`run_info.json` / the filter report) and use the archived data files (Zenodo DOI: TBD) for exact replication.
* Re-running with a different XGBoost / matminer version can change the number of candidates passing
  the final kappa_ionic >= 30 cut; use the archived trained models for the exact published list.
* POTCAR files are VASP-licensed and are not included; `POTCAR_spec` lists the PAW potentials (PBE, potpaw_PBE.54).
  Add the potential used for any element missing from `PAW_MAPPING` (e.g. Bi).

## License
Add a LICENSE file (e.g. MIT) before publishing. Materials Project data are CC BY 4.0 - cite the MP.
