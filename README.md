# Thai Medical Sign Language Recognition — Feature Ablation Study

This repository contains the experiment notebooks for a study on **isolated Thai Sign Language (TSL) recognition** using a Transformer-based model with 2D body and facial keypoints extracted via MediaPipe. The study focuses on a **systematic feature ablation** — examining how different combinations of facial keypoint components affect recognition performance on a medical-domain TSL dataset, with American Sign Language (ASL) used as a larger-scale benchmark for comparison.

---

## Overview

Sign language interpreter shortages limit effective medical communication for deaf patients in Thailand. This study investigates automatic recognition of isolated Thai medical sign language as a step toward bridging that gap.

Rather than introducing a new architecture, the work uses a controlled Transformer backbone and varies the **facial keypoint features** fed into the model — systematically including or excluding components such as lips, eyes, eyebrows, and nose — to understand their individual contributions to recognition accuracy.

Experiments are run on two datasets:
- **TSL-Symptoms** — a newly constructed Thai Sign Language dataset of medical symptoms
- **ASL Signs** — a public American Sign Language benchmark, used for cross-linguistic comparison

---

## Datasets

| Dataset | Language | Source |
|---|---|---|
| TSL-Symptoms Keypoint | Thai Sign Language | [Kaggle — tsl-symptoms-keypoint-extraction](https://www.kaggle.com/datasets/sukanyachinwicha/tsl-symptoms-keypoint-extraction) |
| ASL Signs | American Sign Language | [Kaggle — asl-signs](https://www.kaggle.com/competitions/asl-signs) |

> **Note:** TSL keypoints were extracted using [MediaPipe](https://github.com/google/mediapipe).

---

## Repository Structure

```
NotebookExperiment1/
├── TSL-Experiment/          # Ablation notebooks on the Thai Sign Language dataset
│   ├── TSL-HandsOnly.ipynb          # Baseline: hand keypoints only
│   ├── TSL-HandsFullFace.ipynb      # Hands + all facial keypoints
│   ├── TSL-LipsHands.ipynb          # Hands + lips
│   ├── TSL-LipsNoseHands.ipynb      # Hands + lips + nose
│   ├── TSL-LipsEyesHands.ipynb      # Hands + lips + eyes
│   ├── TSL-EyesNoseHands.ipynb      # Hands + eyes + nose
│   ├── TSL-NoEyebrows.ipynb         # Full face, excluding eyebrows
│   ├── TSL-NoEyes.ipynb             # Full face, excluding eyes
│   ├── TSL-NoLips.ipynb             # Full face, excluding lips
│   └── TSL-NoNose.ipynb             # Full face, excluding nose
│
└── ASL-experiment/          # Ablation notebooks on the ASL benchmark dataset
    ├── ASL-HandsOnly.ipynb          # Baseline: hand keypoints only
    ├── ASL-HandsFullFace.ipynb      # Hands + all facial keypoints
    ├── ASL-LipsOnly.ipynb           # Hands + lips only
    ├── ASL-NoEyebrows.ipynb         # Full face, excluding eyebrows
    ├── ASL-NoEyes.ipynb             # Full face, excluding eyes
    ├── ASL-NoLips.ipynb             # Full face, excluding lips
    └── ASL-NoNose.ipynb             # Full face, excluding nose
```

Each notebook is self-contained and covers data loading, model training, and evaluation for its respective feature configuration.

---

## Model

The backbone is a **Transformer-based sequence classifier** applied to sequences of 2D keypoint coordinates. The architecture is kept constant across all ablation conditions; only the input feature set changes between notebooks.

---

## Requirements

Dependencies vary slightly per notebook, but the core stack is:

- Python 3.x
- TensorFlow / PyTorch *(see individual notebooks)*
- NumPy, Pandas
- scikit-learn
- MediaPipe *(for keypoint format reference)*

---

## Citation

> Sukanya Chinwicha and Worarat Krathu
>
> *(Citation will be added upon publication.)*
