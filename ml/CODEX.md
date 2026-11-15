# CODEX.md
# Project Development Instructions

## 1. Project Context

This repository implements a research-oriented ECG 12-Lead Multi-Head Classification system.

The primary technical specification is defined in `PLAN.md`.

### Current owner-approved research direction (2026-11-04)

The project is now **ECG classification based on feature extraction and
machine learning**. Primary algorithms are XGBoost, LightGBM, and Random
Forest; ResNet/deep learning is not the primary method. This explicit owner
revision supersedes the legacy ResNet baseline sections below where they
conflict. Current M4 scope is feature audit, separate RAW/F0/F1/F2 feature
matrices, label/UNKNOWN audit, and a reusable patient-level split. M4 must
not train a classifier. Do not mix features from distinct filter
conditions within one experiment without a documented methodological reason.

All implementation decisions must be consistent with the approved specifications in that document.

### Project Objectives

Build a reproducible feature-based ECG classification system with:

- 12-lead ECG-derived statistical and waveform features.
- Separate feature matrices for RAW, F0, F1, and F2.
- XGBoost, LightGBM, and Random Forest as primary algorithms.
- Six classification targets with explicit per-head known-label masks.
- Patient-level data splitting.
- Missing-value preservation and train-only imputation if required.
- Reproducible training and evaluation.

### Target Classification Heads

| Head | Output |
|---|---|
| Rhythm | 7-class classification |
| PVC/VES | Binary classification |
| PAC/SVES | Binary classification |
| BBB | 3-class classification |
| AV Block | 5-class classification |
| ST Elevation | Binary classification |

---

## 2. Instruction Priority

Follow these instructions in order:

1. Explicit instructions from the project owner.
2. Technical specifications and constraints in `PLAN.md`.
3. This `CODEX.md`.
4. Existing project conventions and implementation decisions.

If instructions conflict or a technical specification is ambiguous:

- Do not silently choose an interpretation.
- Explain the conflict.
- Describe the available options.
- Ask for clarification when the decision materially affects implementation.

Do not modify the intended model architecture or research objectives without approval.

---

## 3. Development Principles

### 3.1 Research Correctness First

Prioritize:

1. Data integrity.
2. Correct label semantics.
3. Correct ECG preprocessing.
4. Prevention of patient leakage.
5. Reproducibility.
6. Model correctness.
7. Performance optimization.

Do not prioritize model complexity over experimental validity.

### 3.2 Modular Architecture

Keep the following components independent:

- Dataset loading.
- Label harmonization.
- ECG preprocessing.
- Signal quality assessment.
- Model architecture.
- Loss functions.
- Training.
- Evaluation.
- Calibration.
- Inference.

Avoid unnecessary coupling between dataset-specific implementations and model components.

### 3.3 Reproducibility

Every experiment must be reproducible.

Record relevant information, including:

- Random seeds.
- Dataset versions.
- Dataset manifests.
- Preprocessing configuration.
- Model configuration.
- Training configuration.
- Optimizer and scheduler settings.
- Loss weights.
- Checkpoints.
- Evaluation configuration.

Use configuration files rather than hardcoding experiment parameters.

---

## 4. Dataset Management Rules

### 4.1 Raw Data Integrity

- Never modify original raw datasets.
- Never overwrite original ECG recordings.
- Keep raw, intermediate, and processed data separate.
- Do not commit large datasets to Git.
- Do not expose restricted or sensitive clinical data.
- Respect dataset licenses, access requirements, and usage restrictions.

### 4.2 Dataset Inspection

Before implementing a dataset loader:

1. Inspect the actual directory structure.
2. Identify signal file formats.
3. Inspect metadata and annotation files.
4. Identify record identifiers.
5. Identify patient identifiers.
6. Verify sampling frequency.
7. Verify lead ordering.
8. Inspect signal dimensions and duration.
9. Inspect label vocabulary.
10. Identify missing or corrupted records.

Never assume a dataset's structure based only on its name or an online description.

### 4.3 Dataset-Specific Adapters

Keep each dataset loader independent.

Planned datasets:

- Shaoxing-Ningbo / Chapman.
- Leipzig Heart Center.
- MIMIC-IV-ECG.
- PTB-XL.

Each adapter must convert its source data into the project's internal schema without losing source provenance.

Do not assume all datasets provide complete annotations for all six classification heads.

### 4.4 Dataset Provenance

Maintain information about:

- Source dataset.
- Original record ID.
- Original patient ID.
- Internal record ID.
- Label source.
- Original sampling frequency.
- Preprocessing history.

Do not invent missing metadata or patient identifiers.

---

## 5. Label Harmonization Rules

Label semantics must be preserved.

### 5.1 UNKNOWN Handling

Use `-1` to represent UNKNOWN labels.

UNKNOWN must never be interpreted as a negative or absent diagnosis.

For example:

- `0`: Confirmed absent.
- `1`: Confirmed present.
- `-1`: Unknown or unavailable annotation.

For categorical heads, use a documented class-index mapping and a separate UNKNOWN representation.

### 5.2 Label Mapping

- Implement mappings explicitly.
- Keep dataset-specific mappings separate.
- Document every mapping.
- Preserve original source labels.
- Do not infer diagnoses from unrelated annotations.
- Do not automatically convert missing annotations into negative labels.

### 5.3 Label Validation

Implement unit tests for:

- Valid source labels.
- Valid internal labels.
- Unknown labels.
- Invalid labels.
- Mapping consistency.
- Missing-label handling.

Any ambiguous clinical label mapping must be documented and submitted for review.

---

## 6. ECG Preprocessing Rules

All preprocessing must follow the specifications in `PLAN.md`.

### 6.1 Standardization

Target configuration:

- 12 ECG leads.
- Lead order: I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6.
- Sampling frequency: 500 Hz.
- Window duration: 10 seconds.
- Output shape: `[12, 5000]`.

### 6.2 Signal Processing

Before applying preprocessing:

- Verify original sampling frequency.
- Verify amplitude units.
- Verify lead order.
- Identify missing leads.
- Identify clipping and saturation.
- Identify corrupted signals.

Filtering and normalization must be configurable.

Avoid aggressive filtering or normalization that can distort clinically relevant ECG morphology, particularly ST-segment elevation.

### 6.3 Quality Control

Implement quality checks for:

- Missing leads.
- Saturation.
- Near-flat signals.
- Extreme noise.
- Amplitude anomalies.
- Corrupted records.

Record rejected samples and their rejection reasons.

### 6.4 Preprocessing Reproducibility

Store:

- Preprocessing configuration.
- Processing version.
- Sampling frequency.
- Lead ordering.
- Normalization parameters.
- Relevant checksums.

Do not silently change preprocessing behavior between experiments.

---

## 7. Data Splitting and Leakage Prevention

Patient-level splitting is mandatory.

Rules:

1. A patient must not appear in multiple splits within the same dataset.
2. Never perform random segment-level splitting.
3. Perform duplicate-record checks where feasible.
4. Preserve split assignments across experiments.
5. Do not use test data for model selection.
6. Do not use test data for threshold optimization.
7. Do not use external validation data for hyperparameter tuning.

If patient identifiers cannot be reliably linked across datasets, document this limitation rather than assuming cross-dataset patient independence.

Maintain a persistent split manifest.

---

## 8. Model Architecture Rules

The ResNet rules in this section describe legacy deep-learning artifacts
only. They are inactive for the current feature-based research direction.
Current models must consume the numeric columns declared in
`reports/m4_feature_schema.csv`; do not pass metadata, status/reason text,
or variable-length interval strings as predictors.

Implement the architecture described in `PLAN.md`.

### 8.1 Shared Encoder

Baseline architecture:

- 1D ResNet.
- Multi-channel ECG input.
- Shared feature extraction.
- Global representation passed to six classification heads.

### 8.2 Classification Heads

| Head | Output | Loss |
|---|---|---|
| Rhythm | 7 classes | CrossEntropy |
| PVC | Binary | BCEWithLogits |
| PAC | Binary | BCEWithLogits |
| BBB | 3 classes | CrossEntropy |
| AV Block | 5 classes | CrossEntropy |
| ST Elevation | Binary | BCEWithLogits |

Use logits during training.

Apply Softmax or Sigmoid during inference as appropriate.

Keep each head independently testable.

Do not force all diagnoses into a single mutually exclusive classification output.

---

## 9. Loss Functions and Missing-Label Masking

Missing-label masking is a critical requirement.

For each classification head:

- Calculate loss only for valid targets.
- Exclude UNKNOWN targets from loss calculation.
- Do not treat UNKNOWN as negative.
- Normalize losses using valid targets.
- Support batches where different heads have different annotation coverage.

The total loss must follow the weighted multi-task formulation described in `PLAN.md`.

Implement unit tests covering:

- Fully labeled batches.
- Partially labeled batches.
- Different annotation coverage across heads.
- Batches containing UNKNOWN labels.
- Heads with no valid labels.
- Numerical stability.

If a head has no valid targets in a batch, its loss must be handled safely without introducing NaN or invalid gradients.

---

## 10. Training Rules

Use configurable training parameters.

Do not hardcode:

- Batch size.
- Learning rate.
- Number of epochs.
- Optimizer.
- Weight decay.
- Loss weights.
- Class weights.
- Scheduler.
- Augmentation probabilities.

### 10.1 Class Imbalance

Start with the baseline strategy in `PLAN.md`:

- Class-weighted CrossEntropy/BCE.
- Carefully controlled balanced sampling.
- Evaluate Focal Loss only if necessary.

Document the impact of sampling and class weighting on the effective training distribution.

### 10.2 Data Augmentation

Allowed baseline augmentations:

- Amplitude scaling.
- Gaussian noise.
- Small temporal shift.
- Baseline wander simulation.
- Limited lead dropout.

Avoid augmentations that produce physiologically implausible ECG signals or distort P-QRS-T relationships and ST morphology.

### 10.3 Training Reproducibility

Save:

- Model checkpoints.
- Optimizer state.
- Scheduler state.
- Epoch information.
- Best validation metrics.
- Training configuration.
- Random seed.

Support resuming interrupted training.

---

## 11. Evaluation Rules

Evaluation must be performed independently for each head.

### Required Metrics

**Rhythm**
- Macro-F1.
- Per-class sensitivity.
- Per-class specificity.
- Confusion matrix.
- AUROC.

**PVC / PAC**
- F1.
- Sensitivity.
- Specificity.
- AUROC.
- AUPRC.

**BBB**
- Macro-F1.
- Per-class recall.
- Confusion matrix.

**AV Block**
- Macro-F1.
- Per-class recall.
- Confusion matrix.

**ST Elevation**
- Sensitivity.
- Specificity.
- F1.
- AUROC.
- AUPRC.

### Evaluation Constraints

- Do not use accuracy as the primary metric.
- Report results per dataset.
- Report results per class.
- Identify class imbalance.
- Document unsupported or unavailable labels.
- Do not calculate metrics from invalid or UNKNOWN ground truth.

### Threshold Optimization

- Optimize binary thresholds using validation data only.
- Freeze selected thresholds before final testing.
- Never tune thresholds using the test set.

### Calibration

If confidence scores are used, evaluate probability calibration.

For softmax heads, support an Uncertain/Unclassified output when confidence is below the approved threshold.

---

## 12. Code Quality and Testing

### 12.1 Code Standards

- Use Python.
- Prefer type hints.
- Use descriptive function and variable names.
- Keep functions focused and maintainable.
- Avoid unnecessary code duplication.
- Add docstrings for important public functions.
- Handle exceptions explicitly.
- Avoid silent failures.

### 12.2 Testing Requirements

Write unit tests for:

- Dataset loaders.
- Label mappings.
- ECG preprocessing.
- Signal quality checks.
- Patient-level splitting.
- Missing-label masking.
- Model output dimensions.
- Individual classification heads.
- Full model forward pass.
- Inference output formatting.

Run relevant tests after every significant implementation change.

Do not claim a test passed unless it was actually executed successfully.

---

## 13. Project Structure

Follow the project structure defined in the repository and the architecture described in `PLAN.md`.

Recommended separation:

- `configs/`: Experiment configurations.
- `data/`: Raw, intermediate, and processed datasets.
- `docs/`: Technical documentation.
- `src/`: Application and model source code.
- `scripts/`: Executable project scripts.
- `tests/`: Automated tests.
- `experiments/`: Experiment records.
- `checkpoints/`: Model checkpoints.
- `reports/`: Audit and evaluation reports.

Do not introduce unnecessary directories or abstractions.

If a structural change is needed, explain why.

---

## 14. Experiment and Documentation Management

Every major implementation milestone must produce documentation.

Document:

- What was implemented.
- Files created or modified.
- Technical decisions.
- Configuration changes.
- Tests performed.
- Test results.
- Known limitations.
- Remaining tasks.

Maintain experiment configurations so results can be reproduced.

Do not overwrite previous experiment results without explicit approval.

---

## 15. Inference and Deployment

Inference must use the same approved preprocessing configuration as training.

The structured output should include:

- Predicted class or presence.
- Probability/confidence.
- Threshold version.
- Preprocessing version.
- Model version.

Keep training dependencies separate from deployment dependencies where practical.

The system is intended for research and decision-support evaluation, not autonomous clinical diagnosis.

Do not present model predictions as definitive medical diagnoses.

---

## 16. Security and Resource Management

- Never expose credentials, access tokens, or private dataset information.
- Do not upload restricted clinical datasets to external services.
- Do not include large raw datasets in source control.
- Avoid loading entire large datasets into memory unnecessarily.
- Use streaming or batch-based processing where appropriate.
- Check available hardware resources before starting large experiments.
- Do not launch expensive full training runs without explicit authorization.

---

## 17. Milestone-Based Development Workflow

Implementation must follow the milestone sequence in `PLAN.md`.

| Milestone | Scope |
|---|---|
| M1 | Dataset Audit |
| M2 | Label Harmonization |
| M3 | Preprocessing |
| M4 | Baseline Model |
| M5 | Training |
| M6 | Evaluation |
| M7 | Deployment |
| M8 | External Validation |

### Required Workflow for Each Milestone

Before implementation:

1. Read the relevant section in `PLAN.md`.
2. Review previous milestone deliverables.
3. Inspect the existing source code.
4. Identify dependencies and unresolved decisions.
5. Explain the implementation approach.

During implementation:

1. Work only on the approved milestone.
2. Keep changes modular.
3. Add relevant tests.
4. Update documentation.
5. Preserve existing validated functionality.

After implementation:

1. Execute relevant tests.
2. Verify acceptance criteria.
3. Summarize modified files.
4. Document unresolved issues.
5. Produce a milestone completion report.

**Stop after each milestone and wait for project-owner review and approval before proceeding.**

---

## 18. Communication and Reporting

When reporting progress, use this structure:

### Milestone
Current milestone name and objective.

### Implementation Summary
What has been implemented.

### Files Changed
Files created, modified, or removed.

### Validation
Tests executed and their actual results.

### Issues
Errors, unresolved assumptions, or technical limitations.

### Acceptance Criteria
Which criteria have passed or remain incomplete.

### Next Steps
Recommended actions requiring project-owner review.

Do not hide errors or report incomplete work as completed.

Do not automatically proceed to the next milestone.

---

## 19. Final Development Principle

The primary objective is not merely to produce a functioning neural network.

The objective is to build a scientifically reliable, reproducible, and maintainable ECG classification research system.

Prioritize data integrity, clinical label semantics, signal processing correctness, patient-level independence, and trustworthy evaluation.

When uncertain, inspect the data, document the uncertainty, and ask before making consequential assumptions.

**Correctness before complexity. Reproducibility before optimization. Validation before deployment.**
