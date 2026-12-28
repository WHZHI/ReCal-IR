<div align="center">

<h1>Rescore Candidates, Calibrate Extents: Rethinking Semi-Supervised Infrared Small Target Detection</h1>

<p>
  <strong>Hongzhi Wang</strong>, <strong>Yanghui Song</strong>, <strong>Yongpeng Wen</strong>, <strong>Yaping Zhang</strong>,<br>
  <strong>Yanfeng Liu</strong>, and <strong>Nanqing Liu</strong>
</p>

<p>
  <a href="https://whzhi.github.io/ReCal-IR/"><img src="https://img.shields.io/badge/ReCal--IR-Project_Page-146c58.svg" alt="ReCal-IR Project Page"></a>
  <img src="https://img.shields.io/badge/Python-3.8-3776AB" alt="Python 3.8">
  <img src="https://img.shields.io/badge/PyTorch-2.0.1-EE4C2C" alt="PyTorch 2.0.1">
  <img src="https://img.shields.io/badge/MMDetection-3.3.0-2E8B57" alt="MMDetection 3.3.0">
</p>

<p><a href="#overview">Overview</a> · <a href="#datasets">Datasets</a> · <a href="#training">Training</a> · <a href="#evaluation">Evaluation</a> · <a href="#results">Results</a> · <a href="#ablations">Ablations</a></p>

</div>

**Availability.** This repository presents the paper and its experimental results. Source code and model weights are not publicly available.

## Overview

A teacher can confidently detect a small infrared target and still draw a box that is too wide or too tall. **ReCal-IR** (Rescoring and Calibration for Infrared Small Target Detection) separates the decision to retain a detection from the choice of box dimensions for supervision.

We study single-frame detection with approximately 10% of the training frames labeled. Across DAUB, ITSDT-15K and IRDST, ReCal-IR reaches **91.70% mean AP50** and **96.57% mean F1**, improving on Semi-GDINO by 0.78 and 0.56 percentage points, respectively.

### Motivation

![Figure 1. Prompt construction, candidate filtering and box supervision in SeViL, Semi-GDINO and ReCal-IR.](https://whzhi.github.io/ReCal-IR/detections.png)

### Framework

**Semi-GDINO** initializes a teacher and a student from the same supervised Grounding DINO checkpoint. The teacher predicts boxes on a weakly augmented frame. The student learns from the retained boxes on a strongly augmented view. An exponential moving average (EMA) of the student updates the teacher.

![Figure 2. ReCal-IR teacher–student framework showing score adjustment before selection and extent calibration after matching.](https://whzhi.github.io/ReCal-IR/overview.png)

1. **Differential Context Prompting (DCP)** changes the target score before confidence filtering. At the final classification head, DCP adds the difference between learned and reference context encodings to the `target` representation. Both contexts start from the same four tokens, so the initial residual is zero.
2. **Assignment-Preserving Extent Calibration (APEC)** changes the regression targets after Hungarian matching. It adjusts the width and height of matched pseudo-boxes in logit space while preserving their centers and query assignments. Only the student's final matching layer receives these adjusted targets.

At inference, the EMA teacher uses DCP. APEC operates only during training.

[Explore the interactive LayerCAM comparisons and method diagrams →](https://whzhi.github.io/ReCal-IR/)

## Datasets

Each row counts frames in the prepared split used for this study. Dataset names link to the original data records or publication.

| Dataset | Labeled training | Unlabeled training | Test | Labeled share of training |
| :--- | ---: | ---: | ---: | ---: |
| [DAUB](https://doi.org/10.11922/sciencedb.902) | 845 | 8,137 | 4,795 | 9.41% |
| [ITSDT-15K](https://doi.org/10.11922/sciencedb.j00001.00331) | 1,338 | 12,912 | 5,000 | 9.39% |
| [IRDST](https://doi.org/10.1109/TGRS.2023.3235150) | 1,955 | 18,443 | 20,258 | 9.58% |

For DAUB and ITSDT-15K, validation and testing use the same split.

## Training

We train one model per dataset. Stage 1 uses labeled frames for 2,000 supervised iterations. Stage 2 starts from the corresponding Stage 1 model and uses both labeled and unlabeled frames for 3,000 iterations.

| Stage 2 setting | Value |
| :--- | :--- |
| Detector and encoders | Grounding DINO · Swin-T · BERT-base-uncased |
| Object queries | 900 |
| Batch size / random seed | 8 / 42 |
| Optimizer / weight decay | AdamW / 0.0001 |
| Base learning rate | 0.0002, with a 0.1× multiplier for the backbone and language model |
| Linear warmup / maximum gradient norm | 200 iterations / 0.1 |
| Pseudo-label confidence threshold | 0.70 |
| DCP context initialization | `faint compact infrared ground` |
| APEC fitting | Top 300 final-layer predictions per labeled frame, fitting IoU threshold 0.50 |
| Validation interval | 1,000 iterations |

The student learns the context from both labeled and unlabeled examples. APEC uses the frozen supervised model to estimate one width offset and one height offset per dataset. Both remain fixed throughout Stage 2.

## Evaluation

We select runs by EMA teacher AP and report each selected run at iteration 3,000. **Mean** is the average across datasets. The paper does not report per-setting repeat counts.

- **AP** is the mean of the box AP values at IoU thresholds from 0.50 to 0.95 in steps of 0.05. **AP50** and **AP75** use the indicated thresholds.
- At IoU 0.50, **Pr** averages interpolated precision over the attained recall range, **Re** is maximum recall, and **F1** is their harmonic mean.

## Results

### EMA teacher detection results

Values are percentages. ΔAP is the change from Semi-GDINO in percentage points (paper, Table II).

| Dataset | Method | AP | AP50 | AP75 | ΔAP |
| :--- | :--- | ---: | ---: | ---: | ---: |
| DAUB | Semi-GDINO | 55.88 | 89.94 | 61.86 | — |
| DAUB | **ReCal-IR** | **57.00** | **91.19** | **64.05** | **+1.12** |
| ITSDT-15K | Semi-GDINO | 42.54 | 89.11 | 31.41 | — |
| ITSDT-15K | **ReCal-IR** | **43.16** | **89.75** | **32.30** | **+0.62** |
| IRDST | Semi-GDINO | 49.34 | 93.70 | 45.02 | — |
| IRDST | **ReCal-IR** | **50.55** | **94.17** | **47.82** | **+1.21** |

The largest AP75 gain occurs on IRDST, where AP75 increases by **2.80 points**. On every dataset, the improvement at IoU 0.75 exceeds the improvement at IoU 0.50.

<details>
<summary>AP50, precision, recall and F1 for Semi-GDINO and ReCal-IR (Table I excerpt)</summary>

| Dataset | Method | AP50 | Pr | Re | F1 |
| :--- | :--- | ---: | ---: | ---: | ---: |
| DAUB | Semi-GDINO | 89.94 | 91.74 | 99.81 | 95.61 |
| DAUB | ReCal-IR | 91.19 | 93.00 | 99.83 | 96.30 |
| ITSDT-15K | Semi-GDINO | 89.11 | 92.76 | 97.12 | 94.89 |
| ITSDT-15K | ReCal-IR | 89.75 | 94.33 | 96.97 | 95.63 |
| IRDST | Semi-GDINO | 93.70 | 96.46 | 98.64 | 97.54 |
| IRDST | ReCal-IR | 94.17 | 96.96 | 98.59 | 97.77 |
| Mean | Semi-GDINO | 90.92 | — | — | 96.01 |
| Mean | **ReCal-IR** | **91.70** | — | — | **96.57** |

</details>

## Ablations

### Component contributions on IRDST

All four settings share the same starting weights and training schedule. Both settings with APEC use the same fitted offsets (Table III).

| DCP | APEC | AP | AP50 | AP75 |
| :---: | :---: | ---: | ---: | ---: |
| — | — | 49.34 | 93.70 | 45.02 |
| ✓ | — | 49.95 | 93.17 | 46.78 |
| — | ✓ | 49.77 | 93.96 | 45.45 |
| ✓ | ✓ | **50.55** | **94.17** | **47.82** |

DCP alone raises AP75 by 1.76 points while AP50 falls by 0.53 points. Adding APEC to DCP lifts AP50 by 1.00 point and AP75 by another 1.04 points.

<details>
<summary>Box dimensions on 18,640 shared IRDST targets (Table IV)</summary>

| Method | Relative width error (%) ↓ | Relative height error (%) ↓ | Mean IoU ↑ |
| :--- | ---: | ---: | ---: |
| Semi-GDINO | 11.296 | 7.730 | 0.780 |
| Semi-GDINO + APEC | 11.249 | 7.635 | 0.779 |
| Semi-GDINO + DCP | 11.191 | 7.436 | 0.783 |
| **ReCal-IR** | **11.173** | **7.404** | **0.783** |

Adding APEC reduces both size errors. With DCP enabled, mean IoU stays at 0.783 at the reported precision.

</details>

## Acknowledgments

We thank the authors of [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO), [MMDetection](https://github.com/open-mmlab/mmdetection) and the dataset providers. The [ROSE-SAM3 project page](https://yanghuisong.github.io/rose-sam3/) inspired the visual presentation of our project website.
