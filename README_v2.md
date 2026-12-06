# Reliability and explainability under statistical heterogeneity (revised study)

This folder accompanies the revised manuscript

> A. Samdouni, K. Taji, F. Ghanimi. **How Statistical Heterogeneity Affects the Reliability and Explainability of Federated Learning for Plant Disease Diagnosis: A Multi-Seed Empirical Study** (submitted to *Information*, MDPI).

It extends the original 13 runs with 8 new runs (IID with seeds 43 and 44; FedProx and FedBN at α = 0.1 and E = 3 with seeds 42, 43 and 44) and with the analyses of reliability, class-level failures, robustness, field images and explanation quality. Everything described in the original README still applies.

## The 21 runs

| Setting | Partition | E | Algorithm | Seeds | Logs |
|---|---|---|---|---|---|
| S1 | IID | 3 | FedAvg | 42, 43, 44 | `results/logs/fl_results.csv`, `results/logs_v2/fl_results_iid_seed43.csv`, `..._seed44.csv` |
| S2 | Dirichlet α = 0.5 | 3 | FedAvg | 42, 43, 44 | `results/logs/` |
| S3 | Dirichlet α = 0.1 | 3 | FedAvg | 42, 43, 44 | `results/logs/` |
| S4 | Dirichlet α = 0.1 | 1 | FedAvg | 42, 43, 44 | `results/logs/` |
| S5 | Dirichlet α = 0.5 | 1 | FedAvg | 42, 43, 44 | `results/logs/` |
| FedProx | Dirichlet α = 0.1 | 3 | FedProx, μ = 0.01 | 42, 43, 44 | `results/logs_v2/fl_results_fedprox_a01_seed*.csv` |
| FedBN | Dirichlet α = 0.1 | 3 | FedBN (local BN) | 42, 43, 44 | `results/logs_v2/fl_results_fedbn_a01_seed*.csv` |

FedBN logs have two extra columns: `pers_acc_mean` (mean accuracy of the personalized client models, each client's own batch-normalization layers on the shared weights, evaluated on the full test set at rounds 10, 20 and 30) and `pers_acc_clients`.

## New files

```
training/fl_run.py            FedAvg / FedProx / FedBN with process isolation and checkpoint resumption
                              (environment variables: FL_PART, FL_ALPHA, FL_E, FL_SEED, FL_ALGO, FL_MU, ...)
trustworthiness/
  trust_xai.py                test-set probabilities, corruptions, PlantDoc, Grad-CAM (+ noise stability)
  xai_extra.py                leaf masks (GrabCut), background-only / leaf-only test, Grad-CAM vs. occlusion
                              with deletion/insertion curves, cascading randomization sanity check
  leafmask_gc.py              GrabCut leaf segmentation
  lean_xai.py                 the same Grad-CAM / occlusion / deletion-insertion computation for one model,
                              loading only the 380 sample images (used for the IID seeds 43 and 44 on CPU)
  infer_new.py, infer_multi.py  probabilities of the new models on the test set and on PlantDoc
  fetch_test.py               downloads the 8,146 test images from the PlantVillage GitHub repository and
                              checks every file against its git blob hash
analysis_v2/
  common.py                   runs, file locations and metric functions (ECE, risk-coverage, temperature scaling)
  a1_accuracy.py              accuracy, convergence, Welch / paired t-tests, two-way ANOVA (Tables 3, S2)
  a2_reliability.py           calibration, temperature scaling, misclassification AUROC, risk-coverage (Table 4)
  a3_class.py                 per-class F1 vs. number of clients holding the class, confusions (Figure 4)
  a4_robust.py                corruptions and PlantDoc field images (Table 5, Tables S3-S4)
  a5_xai.py                   faithfulness, localization, stability, sanity check (Table 6, Table S7)
  a6_background.py            background shortcut test (Figure 8, Table S8)
  figs.py                     all figures of the revised manuscript
results/
  logs_v2/                    per-round logs of the 8 new runs
  trust/phase1/               softmax probabilities of the 13 original models on the 8,146 test images
                              (probs_clean_<run>.npy, rows in the order of test_labels.npz) and on PlantDoc
                              (probs_plantdoc.npz: labels, image paths and one array per run)
  trust/probabilities_new/    the same for the 8 new runs (probs_clean_<run>.npy, probs_plantdoc_<run>.npy)
  trust/corruptions/          probabilities under 5 corruptions x 3 severities (13 original runs)
  trust/explanations/         Grad-CAM and occlusion maps, deletion/insertion curves (xai_<run>.npz;
                              15 FedAvg runs),
                              sample indices and leaf masks (xai_sample_index.npz), sanity check,
                              background-only / leaf-only probabilities
  summary_v2/                 every table written by analysis_v2
figures_v2/                   every figure of the revised manuscript
```

Run names: `S1_s42` is scenario S1 with seed 42, `FedBN_s43` is FedBN with seed 43, and so on.

## Reproducing the analyses (no GPU needed)

```bash
pip install numpy pandas scipy scikit-learn statsmodels matplotlib
cd analysis_v2
python a1_accuracy.py && python a2_reliability.py && python a3_class.py
python a4_robust.py && python a5_xai.py && python a6_background.py
python figs.py
```

Figures 6 and S4 show test images and need the PlantVillage images (see `trustworthiness/fetch_test.py`).

## Data

PlantVillage (Mohanty et al., 2016) and PlantDoc (Singh et al., 2020, CC BY 4.0) are public and are not redistributed here.
