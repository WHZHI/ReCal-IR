<div align="center">

<h1>Rescore Candidates, Calibrate Extents: Rethinking Semi-Supervised Infrared Small Target Detection</h1>

<p>
  <strong>Hongzhi Wang</strong>, <strong>Yanghui Song</strong>, <strong>Yongpeng Wen</strong>, <strong>Yaping Zhang</strong>,<br>
  <strong>Yanfeng Liu</strong>, and <strong>Nanqing Liu</strong>
</p>

<p>
  <a href="https://whzhi.github.io/ReCal-IR/"><img src="https://img.shields.io/badge/ReCal--IR-Project_Page-146c58.svg" alt="ReCal-IR Project Page"></a>
</p>

<p><em>Rescore candidates before pseudo-label selection, then calibrate box extents after assignment.</em></p>

</div>

## Overview

ReCal-IR targets single-frame semi-supervised infrared small target detection. In the second stage of Semi-GDINO, the model adapts the target score using learned textual context and calibrates the width and height of pseudo boxes after matching.

## Motivation

![Motivation: comparison of SeViL, Semi-GDINO, and ReCal-IR](https://whzhi.github.io/ReCal-IR/detections.png)

The comparison contrasts prompt construction, detection and filtering, and pseudo-box supervision across SeViL, Semi-GDINO, and ReCal-IR.

## Framework

![ReCal-IR framework: Differential Context Prompting and Assignment-Preserving Extent Calibration](https://whzhi.github.io/ReCal-IR/overview.png)

| Module | Where it acts | How it is trained |
| --- | --- | --- |
| **DCP** · Differential Context Prompting | Final classification head | Keeps the `target` token and initializes four prompt vectors from `faint compact infrared ground`. The offset between the current and initial context encodings starts at zero and is updated jointly by the labeled and unlabeled branches. |
| **APEC** · Assignment-Preserving Extent Calibration | Final-layer regression targets for pseudo boxes in the student network | After matching, calibrates the width and height of positive boxes in logit space while keeping centers, assignments, and negative samples unchanged. |

## Project page

Visit the [ReCal-IR project page](https://whzhi.github.io/ReCal-IR/) for interactive LayerCAM response comparisons, module explanations, and detection results.

## Release status

This repository currently provides the project overview and links only. Source code, training configurations, and pretrained weights have not been included at this stage; they will be released here in the future.

## Acknowledgments

ReCal-IR builds on [Grounding DINO](https://github.com/IDEA-Research/GroundingDINO) and follows the visual presentation style of the [ROSE-SAM3 project page](https://yanghuisong.github.io/rose-sam3/).

## Citation

Citation information will be added once the paper is available.
