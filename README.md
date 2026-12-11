# FairFace Multi-Task Classification Project

## Project Overview

This project performs multi-task facial attribute classification on the FairFace dataset.

The three prediction tasks are:

- Gender classification
- Age-group classification
- Race classification

Two frozen Vision Transformer encoders were evaluated:

- facebook/dinov2-base
- google/siglip-base-patch16-224

SigLIP was selected using the internal validation set.

## Final Test Results

| Metric | DINOv2 | SigLIP |
|---|---:|---:|
| Gender Macro F1 | 0.9117 | 0.9228 |
| Age Macro F1 | 0.5085 | 0.5397 |
| Race Macro F1 | 0.6067 | 0.6496 |
| Combined Macro F1 | 0.6756 | 0.7040 |
| Age MAE | 5.2890 | 5.0257 |
| Age RMSE | 8.4677 | 8.1823 |

## Folder Structure

- `notebook/`: complete Google Colab notebook
- `checkpoints/`: best trained classifier checkpoints
- `results/`: metrics, reports, comparisons, and subgroup analysis
- `figures/`: training, comparison, confusion matrix, and subgroup figures
- `report/`: editable Word report and final PDF report
- `environment/`: package versions and execution environment information

## Main Files

- `notebook/FairFace_MultiTask_Project.ipynb`
- `report/FairFace_Project_Report.docx`
- `report/FairFace_Project_Report.pdf`
- `results/final_comparison/final_test_encoder_comparison.csv`
- `results/final_comparison/final_project_summary.json`

## Reproducibility

- Random seed: 42
- GPU: Tesla T4
- Python: 3.12.13
- PyTorch: 2.11.0+cu128
- Transformers: 5.14.0
- Dataset: FairFace 0.25

The dataset files, downloaded encoder weights, and extracted feature tensors are not included in the submission archive because of their large size.

The notebook contains the complete workflow used to obtain and process the dataset and encoder features.

## Weights & Biases

Project:

https://wandb.ai/sahel_sva_19/fairface-multitask-vit

SigLIP training run:

https://wandb.ai/sahel_sva_19/fairface-multitask-vit/runs/fh1cl8t5

Final encoder comparison:

https://wandb.ai/sahel_sva_19/fairface-multitask-vit/runs/xtk59cl3

## Single Image Inference

The notebook includes a final inference section that runs both trained systems on new face images without retraining.

The inference pipeline is:

`Image -> Processor -> Frozen Encoder -> 768-D Feature -> Trained Multi-Task Head -> Gender, Age Group, and Race Predictions`

The demo supports multiple uploaded images, optional face cropping, confidence scores, top predictions, and inference-time comparison.
