# Design: YOLOv8 Preprocessing Journal Draft

## Objective

Create an English-language journal draft using the supplied
`docs/Paper Template General.docx`. The paper focuses on the effect of image
preprocessing on YOLOv8-based uterine fibroid object detection in ultrasound
images.

The paper does not present the experiment as instance segmentation and does not
use the ongoing YOLO26 training as part of its main analysis.

## Working Title

**Effect of Image Preprocessing on YOLOv8-Based Uterine Fibroid Detection in
Ultrasound Images**

## Research Question

How do Lee filtering, bilateral filtering, morphological closing, and their
combinations affect YOLOv8 performance for uterine fibroid detection in
ultrasound images?

## Experimental Scope

The draft reports six existing YOLOv8n object-detection experiments:

1. `baseline`: no additional preprocessing.
2. `lee`: Lee filtering.
3. `bilateral`: bilateral filtering.
4. `closing`: morphological closing.
5. `lee_bilateral`: Lee and bilateral filtering.
6. `full`: Lee filtering, bilateral filtering, and morphological closing.

All reported runs use `yolov8n.pt`, an input size of 416 pixels, batch size 4,
CPU training, and the same 249-image dataset with `miom` and `fetal` classes.
The primary comparison uses validation metrics recorded during training.

## Evidence Sources

- `docs/rekap_hasil_perbandingan_eksperimen.md`
- `runs/detect/runs_yolov8/*/results.csv`
- `runs/detect/runs_yolov8/*/args.yaml`
- Existing experiment figures under `docs/figures/`

The highest observed validation mAP50-95 values are:

| Scenario | Best mAP50-95 |
|---|---:|
| full | 0.8645 |
| lee_bilateral | 0.8518 |
| lee | 0.8483 |
| baseline | 0.8448 |
| bilateral | 0.8371 |
| closing | 0.8246 |

The draft may state that `full` exceeds `baseline` by 0.0197, or 1.97
percentage points. It must not describe this difference as a relative 1.97%
improvement.

## Data-Integrity Disclosure

The historical detection split contains augmented variants from the same source
image in different splits. Of 87 reconstructed sources, 51 occur in more than
one split, including 9 that occur in train, validation, and test. Exact
SHA-256 duplicate overlap is also present.

Consequently:

- all results are described as preliminary or exploratory;
- the paper does not claim unbiased generalization to unseen patients or
  sources;
- the limitation is stated in the abstract, discussion, and conclusion;
- test-set performance is not claimed because the current comparison is based
  on validation metrics;
- a source-grouped, leakage-free rerun is specified as required future work.

## Manuscript Structure

### Abstract

One English paragraph covering clinical motivation, ultrasound quality
challenges, six preprocessing scenarios, YOLOv8n configuration, primary
validation result, the 1.97-point difference, and the preliminary nature of the
finding due to source leakage.

### Keywords

`Uterine fibroid; Ultrasound imaging; Image preprocessing; YOLOv8; Object
detection; Deep learning`

### Introduction

Cover uterine fibroids, ultrasound benefits and interpretation challenges,
speckle noise and weak boundaries, deep-learning-based CAD, YOLOv8, the role of
preprocessing, the research gap, research question, and contributions.

### Method

Include:

- dataset and annotation;
- historical train/validation/test split;
- six preprocessing pipelines;
- YOLOv8n training configuration;
- precision, recall, mAP50, and mAP50-95 definitions;
- experimental comparison protocol.

The split is described factually as 173 train, 37 validation, and 39 test
images. It is not described as source-independent.

### Results and Discussion

Include:

- final-epoch and best-observed validation results;
- ranking of six preprocessing scenarios;
- interpretation of the small mAP50 differences;
- emphasis on mAP50-95 as the stricter localization metric;
- why the full pipeline may improve boundary visibility;
- why individual filters do not consistently outperform baseline;
- practical and scientific limitations, especially source leakage and one-seed
  evaluation.

### Conclusion

State that the full pipeline produced the highest preliminary validation
mAP50-95. Avoid clinical-deployment claims. Require leakage-free source-grouped
validation, independent test evaluation, multiple seeds, and external data
before clinical conclusions.

### References

Use numbered citations in order of appearance. The bibliography should cover
uterine fibroids, ultrasound imaging, speckle noise, Lee filtering, bilateral
filtering, mathematical morphology, YOLO/YOLOv8, medical object detection, and
evaluation metrics. Sources will be verified before being added.

## Tables and Figures

Planned tables:

1. Dataset distribution and class composition.
2. Definition of the six preprocessing scenarios.
3. Shared YOLOv8 training configuration.
4. Final-epoch performance for all scenarios.
5. Best-observed validation performance for all scenarios.

Planned figures:

1. Methodological workflow.
2. Image appearance across preprocessing stages.
3. Baseline versus full-pipeline detections.
4. mAP50-95 curves across all scenarios.

Existing figures are reused only when their content matches the reported
experiment. Captions are rewritten in English and remain self-contained.

## Template Rules

- English language throughout.
- One-column layout.
- Times New Roman 12 for body text.
- Title and author formatting preserved from the template.
- Table titles above tables.
- Figure captions below figures.
- Numbered references using square brackets.
- No page numbering.
- Existing author and affiliation placeholders remain unchanged until the user
  provides final author metadata.

## Deliverables

1. An editable English draft based on the supplied DOCX template.
2. A plain-text or Markdown companion copy for convenient review.
3. Tables populated from the actual experiment CSV files.
4. Explicitly marked passages that require author identity, affiliation, and
   verified literature references before submission.

## Acceptance Criteria

- The draft consistently describes object detection, not segmentation.
- Every numeric result is traceable to an existing experiment artifact.
- Validation results are not mislabeled as test results.
- The leakage limitation is visible and not minimized.
- The title, headings, tables, figures, and references follow the supplied
  template.
- No YOLO26 result is mixed into the preprocessing study.
