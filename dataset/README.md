# 📊 Dataset

The analysis uses the AI-WATCH-KID multimodal behavioural dataset: 99 children (52 ASD and 47 TD), one session per child.

> [!NOTE]
> Raw recordings, tables with one row per child and predictions for individual children are not published. Parental consent covers the publication of aggregated, anonymised results only.

## Files in this folder

| File | Rows × columns | Content |
|---|---|---|
| [`processed/feature_taxonomy.csv`](processed/feature_taxonomy.csv) | 214 × 8 | Category (behavioural, quality, technical), modality, missing fraction and eligibility of every numeric candidate descriptor |
| [`processed/sequence_channel_taxonomy.csv`](processed/sequence_channel_taxonomy.csv) | 14 × 2 | Category of every sequence channel |

## Files used by the notebooks but not published

Notebook 01 creates these files from the raw session recordings; notebooks 02–05 read them.

| File | Rows × columns | Content |
|---|---|---|
| `raw/` | – | Raw session streams: events, gaze, face, object and face landmarks |
| `restricted/` | – | Session table of the submitted analysis |
| `interim/cohort.csv` | one row per child | Child, session and identity-group codes, group, recruitment site, age, age band and partition |
| `interim/session_features.csv` | one row per child | Session descriptors: phase timing, gaze validity, face detection, areas of interest, gaze–object distance, head pose, facial-expression proxies, landmarks, response to name and task indicators |
| `interim/session_events.csv` | one row per child | Balloons presented and popped, name calls, recording length, stream sizes and sampling rates |
| `interim/sequences.npz` | 99 × 160 × 14 | Temporal sequences: 160 bins over the session, 14 channels |
| `processed/sequence_summary_features.csv` | one row per child | Summary statistics of every sequence channel |
| `splits/locked_test_split.csv` | one row per child | Development set (73 children) and locked test set (26 children), seed 42 |
| `splits/cv_folds_development.csv` | five rows per child | Outer folds of the repeated cross-validation, seeds 42–46 |

Sex was not recorded at acquisition and is not part of the dataset.
