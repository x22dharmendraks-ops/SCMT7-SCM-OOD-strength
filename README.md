# SCM concrete strength prediction under distribution shift

Code, trained models and results for the paper

> Singh, D.K., Mauriya, V.K., Mandal, D., Panjala, S.: **Prediction of Compressive Strength for Supplementary-Cementitious-Material Concrete under Distribution Shift using Physics-Informed Features and Weight Regularization in Machine-Learning Models.** SCMT7 & ICSBS2027, Lecture Notes in Civil Engineering, Springer.

Archived release (v1.0.1): https://doi.org/10.5281/zenodo.24886190 (all versions: https://doi.org/10.5281/zenodo.24886189)
Contact: Dharmendra Kumar Singh, dksingh05@ntpc.co.in

---

## What the study does

- **Question:** do machine-learning strength models for concrete with fly ash, slag and silica fume transfer to mixes from new sources, and what lets a neural network match or beat a physics-based equation there?
- **Data:** 5,545 mixes from six public sources are used for development. Three external sets (OOD1 1,014, OOD2 200 and OOD3 3,593 mixes) are used only for testing.
- **Baseline:** a 13-parameter Abrams-type equation with age-dependent cementing-efficiency factors (mean of 1,000 random 80:20 fits).
- **Models:** shallow and deep MLPs (ReLU, sigmoid, SELU), FT-Transformers and CatBoost, on raw masses, physics-informed features or both, with and without decoupled weight decay (AdamW). Every configuration is a three-seed ensemble.
- **Weight-decay choice:** made without the test sets, by leave-one-source-out cross-validation (Rule A and Rule B), reported next to the oracle value.
- **Headline:**
  - The equation reaches point-weighted OOD R² 0.715.
  - Physics-feature networks with Rule B weight decay reach 0.726 to 0.730.
  - The SELU network is above the equation (+0.015, 95% CI +0.002 to +0.032).
  - Networks on raw masses without regularization collapse (0.245).

---

## Repository layout

| Path | Contents |
|---|---|
| top level | All notebooks (see the run order below) |
| `SCMT7_Final_Data/nn_models_*/` | Shallow and deep MLP checkpoints (`.pt`), three seeds per model |
| `SCMT7_Final_Data/ftt_*/` | FT-Transformer checkpoints (`.pt`) |
| `SCMT7_Final_Data/catboost_*/` | CatBoost models (`.cbm`), each with a `.json` sidecar (feature names, physics constants, depth) |
| `SCMT7_Final_Data/loso_wd_selection/` | Leave-one-source-out weight-decay selection: outputs, `fold_signature.json` and the Rule A / Rule B checkpoints |
| `SCMT7_Final_Data/figures/` | Figures |
| `SCMT7_Final_Data/*.csv`, `*.png` | Results (see "Where each result in the paper comes from") |
| `SCMT7_Final_Data/*.xlsx`, `*.json` | Processed datasets and the equation parameters |

The models are 180 files in 60 model families: 162 `.pt` and 18 `.cbm`.

---

## Running the code

The notebooks were written for **Google Colab** and expect all files in `/content/drive/MyDrive/SCMT7_Final_Data`.

- **Simplest:** copy the `SCMT7_Final_Data` folder to `MyDrive` in your Google Drive, then open the notebooks in Colab and run them.
- **Elsewhere:** change `DRIVE_DIR` at the top of each cell. The equation-averaging cell, the LOSO selection, the master ranking and the two UHPC cells also read the folder from the environment variable `SCMT7_DIR`.

**Requirements:** Python 3, PyTorch, NumPy, pandas, SciPy, scikit-learn, CatBoost, SHAP, openpyxl and matplotlib.

### Run order

| Step | Notebook | What it does |
|---|---|---|
| 1 | `SCMT7_Final_Pipeline_Raw_Features.ipynb`, cells 1–3 | Cell 1 cleans the compiled development data (5,663 → 5,545 mixes). Cell 2 runs the 1,000-split study of the equation (`cv_parameters.csv`, `cv_parameter_stats.csv`, `cv_candidates.csv`). Cell 3 averages the 1,000 fits into the published equation (`equation_params_mean1000.json`) and, if the OOD files exist, scores it on OOD1–3 |
| 2 | `OOD3_Rawdata_Creation_Pipeline.ipynb` | Cell 1 rebuilds OOD2 from its original source file (see "OOD2" below). Cell 2 builds OOD3 from Li et al.'s database. Cell 3 removes duplicates within and across the OOD sets and the development set (it rewrites `OOD2.xlsx` with the same 200 rows). Cell 4 computes the OOD shift statistics (`ood_shift_summary.csv`, `ood_feat_OOD1/2/3.csv`, `ood_pca.png`) |
| 3 | `SCMT7_Final_Pipeline_Raw_Features.ipynb`, cells 4–14 | Train the raw-feature models without weight decay (MLPs, CatBoost, FT-Transformers), then evaluate them |
| 4 | `SCMT7_Final_Pipeline_Physics_Features.ipynb`, `SCMT7_Final_Pipeline_Raw+Physics_Features.ipynb` | Train the physics and raw-plus-physics models without weight decay |
| 5 | `SCMT7_Final_Pipeline_Raw_Weight_Decay.ipynb`, `SCMT7_Final_Pipeline_Physics_Weight_Decay.ipynb`, `SCMT7_Final_Pipeline_Raw+Physics+Weight_Decay.ipynb` | Train the weight-decayed models at the oracle values |
| 6 | `SCMT7_Final_Pipeline_Grid_Search.ipynb` | Leave-one-source-out weight-decay selection (Rule A and Rule B), retrains the selected networks on the 80:20 split and saves them to `loso_wd_selection/` |
| 7 | `SCMT7_Final_Pipeline_all_prediction.ipynb` | Cell 1 is the master ranking of every model and the equation on OOD1–3 with the paired bootstrap. Cell 2 is the UHPC stress test of every model |
| 8 | `SCMT7_Final_Pipeline_all_prediction_Extra_work.ipynb` | Cell 1 is the same master ranking as step 7 (no need to run it twice). Cells 2–8: SHAP, physics-consistency tests, figures, partial dependence, the Abrams slope and the composition-gated ensemble. Cell 9: the extended equation for UHPC |
| 9 | `SCMT7_Final_Pipeline_Stress_test.ipynb` | Cell 1: stress tests on extreme mixes. Cell 2: the statistics of Table 1 |

The notebooks in steps 3–5 end with evaluation cells (`SCMT7_Final_Pipeline_Raw+Physics_Features.ipynb` has two). Those cells are superseded by the master ranking in step 7, which produces the numbers in the paper.

**Settings used for every network** (as in the paper):
- 80:20 split by row with seed 42 (4,436 training / 1,109 test mixes);
- Adam, learning rate 0.002, batch 256, squared error;
- a fixed 5,000 epochs without early stopping;
- decoupled weight decay on weight matrices only;
- seeds 0, 1 and 2, with the averaged prediction reported.

The shallow models take a few minutes on a CPU.

---

## Using the trained models

Each `.pt` file is a dictionary containing:
- the weights (`state_dict`);
- the architecture (`hidden`, `activation`, or `width`/`depth`, or the FT-Transformer settings);
- `feature_names` and the `physics_constants` used to build the physics features;
- the input scaling (`x_mean`, `x_std`) and target scaling (`y_mean`, `y_std`);
- `weight_decay` and the training settings.

Load a file with:

```python
import torch
ck = torch.load("loso_wd_selection/checkpoints/selu_phys_losogeo1.21_seed0.pt", map_location="cpu", weights_only=False)
```

`build_features` and `build_net` in the master-ranking cell (step 7) rebuild the features and the network from these fields. The UHPC cell in the same notebook contains its own copy of both.

**Model names** follow `<activation>[_deep]_<features>_<weight decay>_seed<k>`:
- **Features:** none = raw masses, `phys` = 14 physics-informed features, `rawphys` = both (23 inputs; the shared specimen flag is counted once).
- **Weight decay:**
  - no tag = none;
  - `wdX` = value tuned on OOD1–3 (oracle, upper bound only);
  - `losowdX` = Rule A;
  - `losogeoX` = Rule B.
- **Other families:** `fttransformer_d32b1` / `_d32b3` = FT-Transformer with 1 / 3 blocks; `catboost_d4` / `_d8` = CatBoost with depth 4 / 8.

**Main model of the paper:** Rule B SELU, `loso_wd_selection/checkpoints/selu_phys_losogeo1.21_seed{0,1,2}.pt` (OOD wR² 0.730).

**Equation:** `equation_params_mean1000.json` holds the 13 parameters used for every equation result in the paper.

Retraining from scratch gives results within about 0.001 R² of the paper for the strongly regularized networks. Differences come from hardware and library versions, so use the saved models to reproduce the exact numbers.

---

## Where each result in the paper comes from

| Paper | File |
|---|---|
| Table 1 | Cell 2 of `SCMT7_Final_Pipeline_Stress_test.ipynb`, from `Concrete_Compressive_Strength_Dataset_Deduplicated.xlsx` |
| Section 2.2 (equation parameters, coefficient of variation, held-out R²) | `equation_params_mean1000.json`, `cv_parameters.csv`, `cv_parameter_stats.csv` |
| Section 2.1 ("at most 1.4% outside the training range") | `ood_shift_summary.csv` |
| Table 2 (OOD column) and Table 4 | `ood_all_models_ranked.csv` (seed ensembles, paired-bootstrap CIs), `ood_all_models_by_seed.csv` |
| Table 3 and Fig. 1 | `loso_wd_selection/` |
| Section 4.1, feature attributions | `shap_*.csv`, `shap_*.png` |
| Section 4.1, physics checks | `physics_consistency_*`, `pd_all_variables.csv`, `abrams_k2_by_scm.csv` |
| Section 4.1, stress tests | `stress_test_scenarios.csv` |
| Section 4.1, UHPC | `uhpc_all_models_ranked.csv`, `uhpc_predictions_all_models.csv`, `uhpc_equation_extension.csv`, `uhpc_equation_extension_predictions.csv` |

**Note on the equation in the supplementary cells:** the SHAP, physics-consistency, partial-dependence, Abrams-slope and stress-test cells draw the equation with the earlier all-data fit (K = 9.34465, ...). That fit is within 0.7% of the published parameters, and its constants are also the ones used to build the physics features. All equation results in the paper use `equation_params_mean1000.json`.

---

## UHPC stress test and the extended equation

Every model, the equation included, fails on 810 ultra-high-performance concrete mixes (`UHPC_data.xlsx`, Marani et al. 2020, all taken as cubes): the equation gives R² 0.07 and underpredicts by 30 MPa on average.

Cell 9 of `SCMT7_Final_Pipeline_all_prediction_Extra_work.ipynb` keeps the 13 published parameters fixed and adds the following terms, which all vanish for ordinary concrete:
- add **0.46 QP + 0.77 LP** inside the bracket of Eq. (1), where QP is quartz powder and LP is limestone powder in kg/m³;
- multiply Eq. (3) by **1.17 (1 + 0.0014 Fi)**, where Fi is steel fibre in kg/m³.

With these terms R² rises to 0.77 in 10-fold blocked cross-validation (contiguous blocks of rows; the rows are grouped by study). Nano silica and curing temperature added nothing. The cell also reports the other variants and a drop-one-term ablation.

---

## Data sources, licences and changes

The datasets come from the sources below; please cite them. Processed versions are included here where the source licence allows it.

| Data | Used as | Source | Licence | In this repository | Changes made |
|---|---|---|---|---|---|
| Yeh, UCI Concrete Compressive Strength | development | Yeh (1998), Cem. Concr. Res. 28(12) 1797–1808; UCI doi 10.24432/C5PK67 | CC BY 4.0 | yes, inside the compiled development files | merged, duplicates removed |
| Guangxi University | development | Ke & Qiu (2024), Mendeley Data, doi 10.17632/zrsbhndz9f.1 | CC BY 4.0 | yes, as above | merged, duplicates removed |
| Liu, Mo & Lee | development | Mendeley Data, doi 10.17632/npwgdyy4np.2; Liu et al. (2026), Results in Engineering 30, 110262 | CC BY 4.0 | yes, as above | merged, duplicates removed |
| Shah et al. (silica fume) | development | Shah et al. (2022), Materials 15(15) 5436, doi 10.3390/ma15155436 | CC BY 4.0 (article) | yes, as above | merged, duplicates removed |
| CIC Lab NTUST | development | ciclab ntust (2024), High Performance Concrete Data, figshare, doi 10.6084/m9.figshare.25139018; Cheng, Cao & Dao-Thi (2023), Expert Syst. Appl. 212, 118605, doi 10.1016/j.eswa.2022.118605 | CC BY 4.0 | yes, as above | merged, duplicates removed |
| Rathakrishnan et al. | development | Rathakrishnan et al. (2022), Sci. Rep. 12, 9539, doi 10.1038/s41598-022-12890-2 (supplementary file) | CC BY 4.0 (article) | yes, as above | merged, duplicates removed |
| OOD1 | external test | Zhao et al. (2026), Buildings 16(14) 2781, doi 10.3390/buildings16142781 | CC BY 4.0 (article) | yes, `OOD1_Rawdata.xlsx`, `OOD1.xlsx` | 60:40 coarse-to-fine split imputed from total aggregate; cube specimen assumed; duplicates removed |
| OOD2 | external test | Inqiad et al. (2023), Heliyon 9(11) e22036, doi 10.1016/j.heliyon.2023.e22036 (supplementary file mmc1) | CC BY-NC-ND 4.0 | **no**; rebuilt by cell 1 of `OOD3_Rawdata_Creation_Pipeline.ipynb` | slag 0, age 28 days; 64 of 231 rows labelled cylinder (traced to Yeh 1998 and Bouzoubaâ & Lachemi 2001), the rest cube; 31 exact repeats removed (200 mixes) |
| OOD3 | external test | Li, Yang, He & Gong (2026), Blended Cement Concrete Database v1, Zenodo, doi 10.5281/zenodo.18080350; article: npj Comput. Mater., doi 10.1038/s41524-026-02304-6 | CC BY-NC 4.0 | yes, OOD3 files only (non-commercial use; see note below) | no calcined clay or limestone; specimen from aspect ratio (≈1 cube, ≈2 cylinder, others dropped); duplicates and matches to development records removed |
| UHPC | stress test | Marani, Jamali & Nehdi (2020), Materials 13(21) 4757, doi 10.3390/ma13214757 (Supplementary Table S2); same 810 rows as Kashem et al. (2023), Mendeley Data, doi 10.17632/85r7bh4zsz.1 | CC BY 4.0 | yes, `UHPC_data.xlsx` | coarse/fine aggregate from Table S2 gravel/sand; all rows labelled cube (not reported in the source); ingredients outside the 10-column format kept on a second sheet |

**OOD2.** The source licence does not allow sharing modified versions, so OOD2 is not included. To rebuild it:
1. Download `1-s2.0-S2405844023092447-mmc1.xlsx` from the article page.
2. Put it in `SCMT7_Final_Data` in your Google Drive (`MyDrive/SCMT7_Final_Data`).
3. Run cell 1 of `OOD3_Rawdata_Creation_Pipeline.ipynb`.

The cell reproduces the files used in the paper exactly: 231 rows with 64 labelled cylinder, and 200 rows after removing repeats with 61 labelled cylinder.

**OOD3.** The OOD3 files are adapted from Li et al.'s Blended Cement Concrete Database and stay under its licence, CC BY-NC 4.0 (https://creativecommons.org/licenses/by-nc/4.0/): they may be used and shared for non-commercial purposes only, with credit to the source. The MIT licence of this repository does not apply to them. The changes made are listed in the table above; `OOD3_Rawdata_Creation_Pipeline.ipynb` rebuilds them from the database file on Zenodo.

---

## AI assistance

Parts of the code in this repository were written with the help of an AI agent (Claude, Anthropic). The authors ran the code in Google Colab notebooks and take responsibility for the results.

## Licence

- **Code:** MIT License (see `LICENSE`).
- **Datasets:** they remain under their original licences, listed above. In particular, the OOD3 files are CC BY-NC 4.0 (non-commercial only), not MIT.

## How to cite

Please cite the paper above and this repository (https://doi.org/10.5281/zenodo.24886190).
