<div align="center">

# 🧠 Multimodal Behavioural Modelling for ASD/TD Classification

**Eye tracking · head pose · facial expression · facial landmarks · response to name**

*Task-specific behavioural analysis of 99 children, evaluated without data leakage and with explicit control of recording quality*

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.10-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-models-F7931E?logo=scikitlearn&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-5%20notebooks-F37626?logo=jupyter&logoColor=white)
![Children](https://img.shields.io/badge/Children-52%20ASD%20%2B%2047%20TD-0072B2)
![Status](https://img.shields.io/badge/Manuscript-under%20review-lightgrey)

[Overview](#-overview) •
[Key results](#-key-results) •
[Study design](#-study-design) •
[Dataset](#-dataset) •
[Repository](#-repository-structure) •
[Run](#-running-the-code) •
[Questions](#-frequently-asked-questions) •
[Limitations](#-limitations)

</div>

---

## 📌 Overview

This repository accompanies a manuscript under review on the classification of children with autism spectrum disorder (ASD) and typically developing (TD) children from synchronised behavioural recordings. It contains five executed notebooks with saved outputs, the parser of the raw recordings, configuration files, aggregated result tables and figures. Data of individual children are not included.

| | |
|---|---|
| 🎯 **Task** | Binary classification, ASD (positive class) vs TD; one session per child |
| 👧 **Cohort** | 99 children: 52 ASD, 47 TD |
| 🎬 **Protocol** | Six standardised phases (F1–F6), 249 s of active tasks |
| 🧮 **Inputs** | 149 session descriptors (90 behavioural, 28 recording-quality, 31 technical) and temporal sequences (160 bins × 14 channels) |
| ⭐ **Main model** | L2-regularised logistic regression on the 90 behavioural descriptors |
| 🔒 **Evaluation** | Locked test set (26 children), nested group cross-validation (73 children), repeated group cross-validation (99 children) |

> [!IMPORTANT]
> The estimates describe the separation of children with an established diagnosis from TD children in one cohort. They are internal estimates, not evidence of screening or diagnostic performance.

---

## 🏆 Key results

### Main findings

1. **Behavioural descriptors separate the groups.** The logistic regression reaches ROC-AUC **0.960 [0.920, 0.990]** in repeated group cross-validation on all 99 children and **0.988 [0.946, 1.000]** on the locked test set.
2. **More complex models are not significantly better.** After Holm correction, neither gradient boosting nor temporal neural networks outperform the logistic regression.
3. **Recording quality also carries group information.** Quality and technical variables alone give ROC-AUC 0.901 [0.832, 0.959], so absolute values must be read with caution.
4. **The behavioural signal remains when quality is balanced.** In 26 quality-matched pairs, behavioural descriptors keep ROC-AUC 0.946 against 0.840 for quality and technical variables (difference +0.106 [0.003, 0.214]).

### Repeated group cross-validation, full cohort (99 children)

| Model | Input | ROC-AUC [95 % CI] | Brier score | ECE | ROC-AUC in 26 quality-matched pairs |
|---|---|:---:|:---:|:---:|:---:|
| ⭐ **Logistic regression (L2)** | Behavioural | **0.960 [0.920, 0.990]** | 0.082 | 0.069 | 0.946 [0.882, 0.991] |
| XGBoost | Behavioural | 0.960 [0.922, 0.988] | 0.079 | 0.044 | 0.921 [0.841, 0.978] |
| Logistic regression (L2) | All descriptors | 0.972 [0.945, 0.995] | 0.066 | 0.062 | 0.973 [0.929, 1.000] |
| Logistic regression (L2) | Quality and technical only | 0.901 [0.832, 0.959] | 0.123 | 0.097 | 0.840 [0.724, 0.952] |

### Locked test set (13 ASD, 13 TD)

| Model | Input | ROC-AUC [95 % CI] | Sensitivity | Specificity | F1 | Brier score |
|---|---|:---:|:---:|:---:|:---:|:---:|
| ⭐ **Logistic regression (L2)** | Behavioural | **0.988 [0.946, 1.000]** | 1.000 | 0.769 | 0.897 | 0.088 |
| XGBoost | Behavioural | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 1.000 | 0.036 |
| InceptionTime | Behavioural sequences | 1.000 [1.000, 1.000] | 1.000 | 0.846 | 0.929 | 0.052 |
| Logistic regression (L2) | All descriptors | 0.964 [0.877, 1.000] | 0.923 | 0.846 | 0.889 | 0.152 |
| Logistic regression (L2) | Quality and technical only | 0.834 [0.662, 0.986] | 0.615 | 0.846 | 0.696 | 0.190 |

95 % confidence intervals: bootstrap over identity groups (2000 resamples). Decision threshold: 0.5, fixed in advance. Results of all models: [`tab5_01_locked_test.csv`](artifacts/tables/tab5_01_locked_test.csv).

**Permutation test.** With 1000 label permutations between identity groups and full refitting, the observed ROC-AUC was 0.954 and the maximum under permutation 0.723 (p < 0.001). The test uses one cross-validation split; 0.960 is the mean over five repeats.

<p align="center">
  <img src="figures/6_roc_locked_test.png" width="720" alt="ROC curves on the locked test set">
</p>
<p align="center"><em><b>Figure 6.</b> ROC curves on the locked test set: (a) models with behavioural inputs; (b) logistic regression on all descriptors (ALL), behavioural descriptors (BEH) and quality and technical variables (QUAL).</em></p>

<p align="center">
  <img src="figures/8_descriptor_contributions.png" width="720" alt="Contributions of descriptors and modalities to the logistic regression">
</p>
<p align="center"><em><b>Figure 8.</b> Contributions to the logit of the logistic regression on the locked test set: (a) ten leading descriptors (hatched: negative coefficient); (b) share by modality.</em></p>

<details>
<summary><b>Names of the ten leading descriptors (D1–D10)</b></summary>

| Code | Descriptor | Modality | Coefficient | Share of total (%) |
|---|---|---|:---:|:---:|
| D1 | `all_std_Treact_norm` | Response to name | −0.109 | 3.13 |
| D2 | `all_mean_Gsteady` | Gaze | −0.132 | 3.01 |
| D3 | `F1_Gsteady` | Gaze | −0.132 | 3.01 |
| D4 | `F2_head_left_ratio` | Head pose | −0.130 | 2.75 |
| D5 | `gaze_object_distance_p75` | Gaze | +0.130 | 2.58 |
| D6 | `F4_head_left_ratio` | Head pose | −0.108 | 2.41 |
| D7 | `au12_std` | Facial expression | +0.101 | 2.33 |
| D8 | `F4_Treact_norm` | Response to name | −0.086 | 2.32 |
| D9 | `all_mean_Gfollow` | Gaze | −0.120 | 2.25 |
| D10 | `F3_Gfollow` | Gaze | −0.120 | 2.25 |

D2 and D3 carry the same values, as do D9 and D10, because each underlying indicator is defined in one phase only. All ten coefficients keep their sign in all 25 outer-fold models.

</details>

---

## 🔬 Study design

### Six-phase protocol

```mermaid
flowchart LR
    F1["👁️ F1<br/>Steady object<br/>40 s"] --> F2["🔊 F2<br/>Name call<br/>10 s"]
    F2 --> F3["↔️ F3<br/>Object tracking<br/>40 s"]
    F3 --> F4["🔊 F4<br/>Name call<br/>10 s"]
    F4 --> F5["🎈 F5<br/>Balloon popping<br/>35 s"]
    F5 --> F6["🎬 F6<br/>Animated video<br/>114 s"]
```

### From recordings to evaluation

```mermaid
flowchart TB
    R["Synchronised recordings<br/>gaze · head pose · face · stimulus events"] --> D["Session descriptors<br/>224 columns → 149 descriptors"]
    R --> S["Temporal sequences<br/>160 bins × 14 channels"]
    D --> B["Behavioural (90)<br/>main input"]
    D --> Q["Quality (28) and technical (31)<br/>control input"]
    B --> P
    Q --> P
    S --> P["Fitted inside training folds only<br/>filtering · imputation · scaling · tuning"]
    P --> M1["Tabular models<br/>logistic regression, SVM, trees,<br/>XGBoost, LightGBM, FT-Transformer"]
    P --> M2["Temporal models<br/>ResNet-1D, BiLSTM,<br/>Transformer, InceptionTime"]
    M1 --> E["Discrimination · calibration · paired tests<br/>permutation test · quality-matched pairs"]
    M2 --> E
```

### Evaluation without leakage

```mermaid
flowchart TB
    A["99 children · 96 identity groups"] --> L["🔒 Locked test set<br/>26 children (13 ASD, 13 TD)"]
    A --> V["Development set<br/>73 children (39 ASD, 34 TD)"]
    V --> N["Nested group cross-validation<br/>5 repeats × 5 outer folds, 4 inner folds"]
    N --> C["Configurations frozen"]
    C --> L
    C --> F["Repeated group cross-validation<br/>all 99 children, 5 × 5 folds"]
```

- Children who may be the same person share an **identity group**, which is never split between training and evaluation.
- Every fitted step (filtering, median imputation, scaling, hyperparameter selection) uses the training part only.
- Paired differences use the bootstrap, the DeLong test and the corrected resampled t-test, with Holm correction.

### From 224 columns to 149 descriptors

| Step | Remaining |
|---|:---:|
| Columns of the session table | 224 |
| Identifiers and metadata removed | 214 |
| Structurally missing descriptors removed (30) | 184 |
| More than 40 % missing values (18) | 166 |
| Constant descriptors (17) | **149** |

These counts describe the full cohort. In modelling, the same rules are fitted inside each training fold.

---

## 📊 Dataset

**Source.** The data come from the original AI-WATCH-KID multimodal behavioural dataset, collected in Astana, Kazakhstan, with the AI-WATCH-KID information system. Children with ASD were recruited through Psychological and Pedagogical Correction Cabinet No. 2 and TD children through Bereke Kindergarten No. 56. All sessions were recorded from 12 to 22 February 2026.

**Equipment.** Tobii Dynavox PCEye 5 eye tracker mounted on the laptop keyboard and calibrated before the protocol, and a webcam. Head pose, facial-expression proxies and landmarks were derived with MediaPipe Face Mesh.

| Characteristic | TD | ASD |
|---|:---:|:---:|
| Children | 47 | 52 |
| Development set / locked test set | 34 / 13 | 39 / 13 |
| Age recorded | 32 | 52 |
| Age, years: median [Q1, Q3]; range | 3.0 [3.0, 3.0]; 2–6 | 3.0 [2.0, 4.0]; 2–8 |
| Recording-quality composite: median [Q1, Q3] | 0.94 [0.90, 0.95] | 0.83 [0.73, 0.91] |

**Included.** Classification of all 214 candidate descriptors, description of the sequence channels, aggregated result tables and figures. File descriptions: [`dataset/README.md`](dataset/README.md).

**Not included.** Raw recordings, tables with one row per child and predictions for individual children are not publicly available. Parental consent covers the publication of aggregated, anonymised results only, and children's personal data are protected.

**Ethics.** Approved by the Ethics Committee of the National Scientific and Practical Center for the Development of Special and Inclusive Education, Ministry of Education of the Republic of Kazakhstan (Protocol No. 1, 14 November 2025; approval issued on 1 December 2025). Written informed consent was obtained from parents or legal guardians.

---

## 📁 Repository structure

```text
.
├── README.md
├── requirements.txt            exact package versions
├── configs/
│   ├── experiment.yaml         seeds, protocol, evaluation scheme, metrics
│   └── search_spaces.yaml      hyperparameter search spaces and budgets
├── dataset/
│   ├── README.md               structure of the data used by the notebooks
│   └── processed/              classification of descriptors and sequence channels
├── notebooks/                  five executed notebooks
├── src/analysis_tools/         parser of the raw session streams
├── artifacts/
│   ├── tables/                 aggregated result tables
│   └── trials/                 configurations selected in the inner folds
└── figures/                    figures 1–8 and S1–S4, S7–S9
```

### Notebooks

| # | Notebook | Purpose |
|:---:|---|---|
| 1️⃣ | [Dataset analysis and research design](notebooks/01_dataset_analysis_and_research_design.ipynb) | Parsing of recordings, cohort, data-quality audit, descriptor selection, locked test split |
| 2️⃣ | [Feature analysis and leakage-safe preprocessing](notebooks/02_feature_analysis_and_leakage_safe_preprocessing.ipynb) | Associations with the group, redundancy, structure, cross-validation folds |
| 3️⃣ | [Baseline models and error diagnostics](notebooks/03_baseline_models_and_error_diagnostics.ipynb) | Naive, statistical and classical models on three information sets |
| 4️⃣ | [Modern models and comparative diagnostics](notebooks/04_modern_models_and_comparative_diagnostics.ipynb) | Gradient boosting, FT-Transformer and temporal neural networks |
| 5️⃣ | [Additional experiments and statistical evaluation](notebooks/05_additional_experiments_and_statistical_evaluation.ipynb) | Locked test, paired tests, permutation test, quality control, calibration, interpretation |

<details>
<summary><b>Figures</b></summary>

| File | Content |
|---|---|
| [`1_six_phase_protocol.png`](figures/1_six_phase_protocol.png) | Six-phase protocol |
| [`2_acquisition_and_processing_pipeline.png`](figures/2_acquisition_and_processing_pipeline.png) | Data acquisition and processing |
| [`3_feature_extraction_and_evaluation_pipeline.png`](figures/3_feature_extraction_and_evaluation_pipeline.png) | Feature extraction, training and evaluation |
| [`4_gaze_feature_distributions.png`](figures/4_gaze_feature_distributions.png) | Distributions of gaze descriptors |
| [`5_phase_specific_characteristics.png`](figures/5_phase_specific_characteristics.png) | Quality and task indicators by phase |
| [`6_roc_locked_test.png`](figures/6_roc_locked_test.png) | ROC curves, locked test set |
| [`7_reliability_diagram.png`](figures/7_reliability_diagram.png) | Reliability diagram |
| [`8_descriptor_contributions.png`](figures/8_descriptor_contributions.png) | Descriptor and modality contributions |
| [`S1_correlation_heatmap.png`](figures/S1_correlation_heatmap.png) | Correlation of descriptors |
| [`S2_pca_projection.png`](figures/S2_pca_projection.png) | PCA projection |
| [`S3_tsne_projection.png`](figures/S3_tsne_projection.png) | t-SNE projection |
| [`S4_temporal_profiles.png`](figures/S4_temporal_profiles.png) | Temporal profiles |
| [`S7_learning_curves.png`](figures/S7_learning_curves.png) | Learning curves |
| [`S8_training_loss_curves.png`](figures/S8_training_loss_curves.png) | Training and validation loss |
| [`S9_age_distribution.png`](figures/S9_age_distribution.png) | Age distribution |

</details>

---

## 🚀 Running the code

```bash
git clone https://github.com/amirbayaiz-svg/Multimodal-Behavioral-Modeling-for-ASD-TD-Classification.git
cd Multimodal-Behavioral-Modeling-for-ASD-TD-Classification
python -m pip install -r requirements.txt
python -m pip install torch==2.10.0+cu126 --index-url https://download.pytorch.org/whl/cu126
python -m jupyter lab
```

All notebooks are published with their saved outputs, so every table and figure can be inspected without running the code. Running the code again requires data that are not public:

| Notebook | Input data (not public) |
|---|---|
| 01 | Raw session recordings |
| 02–05 | De-identified session tables and sequences produced by notebook 01, run in numerical order |

The expected files and their structure are described in [`dataset/README.md`](dataset/README.md).

- **Seeds:** 42 for the locked test split and inner folds; 42–46 for the five outer repeats.
- **Environment:** Python 3.10, Windows 11. Temporal networks use a CUDA GPU when available.
- **Fonts:** figures are drawn in Times New Roman, which must be installed.

---

## ❓ Frequently asked questions

<details>
<summary><b>Why is logistic regression the main model if XGBoost and InceptionTime reach 1.000 on the test set?</b></summary>

The test set has 26 children and the confidence intervals overlap. The difference between logistic regression and XGBoost is −0.012 [−0.054, 0.000] on the test set and 0.000 [−0.028, 0.029] on the full cohort. The simpler and interpretable model is therefore kept.

</details>

<details>
<summary><b>Could the high ROC-AUC reflect recording quality instead of behaviour?</b></summary>

Partly. Quality and technical variables alone give ROC-AUC 0.901. They are excluded from the main model, and the analysis is repeated under quality thresholds (0.941 at gaze validity ≥ 0.7) and in 26 quality-matched pairs (0.946 against 0.840). The behavioural signal remains, but an influence of recording conditions cannot be fully excluded.

</details>

<details>
<summary><b>Was the test set used for feature or model selection?</b></summary>

No. It was separated before the feature analysis, and all configurations were fixed before it was used.

</details>

<details>
<summary><b>Were age and sex controlled for?</b></summary>

Sex was not recorded, and age is missing for 15 TD children, so neither was used as a covariate. Recorded ages do not differ between the groups (Mann–Whitney p = 0.717), and in children aged 2–3 years the ROC-AUC is 0.956 [0.899, 0.994].

</details>

<details>
<summary><b>Is there an external validation?</b></summary>

No. No public dataset with the same tasks and signals was found; the candidates that were checked are listed in [`tab5_13_external_candidates.csv`](artifacts/tables/tab5_13_external_candidates.csv).

</details>

<details>
<summary><b>Can the model be used for screening or diagnosis?</b></summary>

No. This is research code evaluated in one cohort with a case–control design. Clinical use would require independent, prospective, multicentre validation.

</details>

---

## 🚧 Limitations

- One cohort of 99 children; the locked test set has 26 children, so intervals are wide.
- Each group was recruited at one institution, so group and recruitment site cannot be separated.
- Recording quality differs between the groups.
- Diagnostic instrument, symptom severity and developmental level are not documented in the dataset.
- Sex was not recorded and age is missing for 15 TD children; these data cannot be obtained retrospectively.
- Facial action-unit and smile indicators are geometric proxies that were not validated in young children.

---

## 📝 Citation and reuse

The manuscript is under review; full bibliographic details will be added after publication. Until then, please cite this repository by its title and URL.

No open licence has been assigned yet. Please contact the authors before reusing the code or the materials.

**Funding.** Science Committee of the Ministry of Science and Higher Education of the Republic of Kazakhstan, grant No. AP26105045.
