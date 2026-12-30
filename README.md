# Multi-Class Bone & Fracture Segmentation in Musculoskeletal X-Rays

[![PyTorch](https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg)](https://pytorch.org/)
[![CUDA](https://img.shields.io/badge/CUDA-12.4-76b900.svg)](https://developer.nvidia.com/cuda-toolkit)
[![Dataset](https://img.shields.io/badge/Dataset-FracAtlas%20(719%20Scans)-blue.svg)](https://www.nature.com/articles/s41597-023-02432-4)

End-to-end **3-class semantic segmentation** (**Background**, **Intact Bone**, and **Bone Fracture**) on musculoskeletal radiographs from the **FracAtlas** dataset. Designed to overcome severe class imbalance (**0.20% fracture pixels**, 1:429 ratio), 1–3 px hairline fissures, missing native bone labels, and 6 GB consumer GPU memory constraints.

---

## Key Highlights

- **Zero-Shot Bone Ground Truth via Coordinate-Aligned FleXray:** Transferred skeletal priors across **55 bone classes** using the MIT CSAIL **FleXray** foundation model, deriving an exact inverse letterbox unpadding transform ($\mathcal{T}_{\text{unpad}}$) that raises fracture-in-bone containment to **80.10%** across all 719 scans (`64.94 s` total, ~11.1 FPS).
- **+42.11% Fracture Recall Gain:** Replaced unweighted Cross-Entropy + Dice with **Multi-Class Focal Tversky Loss** ($\alpha=0.7, \beta=0.3, \gamma=1.33$) and **Additive Spatial Attention Gates**, lifting Fracture Recall from `0.2629` $\rightarrow$ **`0.3736`** and Fracture DSC from `0.3306` $\rightarrow$ **`0.3552`**.
- **-23.3% Boundary Error ($\text{HD}_{95}$) Reduction:** Added a **Euclidean Signed Distance Map (SDM) Boundary Loss** at $512 \times 512$ resolution, reducing 95th-percentile Hausdorff Distance from `326.80 px` $\rightarrow$ **`250.54 px`**.
- **57.91% Peak Precision via Anatomical Prior Gating:** A two-stage **Hierarchical Cascade** ($M_{\text{fracture}} \cap M_{\text{bone}}$) eliminates **2,440 out-of-bone false-positive pixels** along soft tissue and foreign markers.
- **Consumer-GPU Efficient:** Trains $512 \times 512$ models under **<2.3 GB VRAM** (RTX 4050 6 GB) via gradient accumulation, with **`18.4–92.7 FPS`** real-time inference.

---

## Visual Results

### 4-Panel Diagnostic Output (`samples/outputs/`)
Each strip shows **Raw Input | Ground Truth | Predicted Class Map | Clinical Overlay** (*Cyan = Intact Bone, Red = Fracture*):

![Sample Prediction IMG0003298](samples/outputs/3class_boundary_IMG0003298.png)
![Sample Prediction IMG0003374](samples/outputs/3class_boundary_IMG0003374.png)

### Architecture & Pipeline Overview
![Attention U-Net Architecture](figures/fig3_attention_unet_architecture.png)

---

## Benchmark Results (63 Unseen Test Scans)

### Phase 1: Binary Fracture Segmentation Ablation
| Stage | Model & Resolution | Loss Function | Fracture DSC | Fracture IoU | Precision | Recall |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: |
| 1 | Baseline U-Net ($256 \times 256$) | BCE + Soft Dice | `0.1724` | `0.0943` | `0.1092` | `0.4085` |
| 2 | Attention U-Net ($256 \times 256$) | Focal Tversky | `0.1892` | `0.1045` | `0.1597` | `0.2320` |
| 3 | Attention U-Net ($512 \times 512$) | Focal Tversky | `0.1968` | `0.1092` | `0.1855` | `0.2097` |
| 4 | **Boundary Attention U-Net ($512 \times 512$)** | **Focal Tversky + SDM** | **`0.2075`** | **`0.1157`** | **`0.2660`** | `0.1701` |

### Phase 2: 3-Class Segmentation Master Benchmark (Background / Bone / Fracture)
| Stage | Pipeline ($N=63$ Test Scans) | Res | Macro DSC | Bone DSC | Fracture DSC | Recall | Precision | $\text{HD}_{95}$ | Speed |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Baseline 3-Class U-Net | 256 | `0.7111` | `0.8238` | `0.3306` | `0.2629` | `0.4453` | `164.65 px` | `92.7 FPS` |
| 2 | **3-Class Attention U-Net (FTL)** | 256 | `0.7103` | `0.8018` | **`0.3552`** | **`0.3736`** | `0.3385` | **`133.66 px`** | `71.8 FPS` |
| 3 | High-Res 3-Class Attention U-Net | 512 | `0.6749` | `0.7800` | `0.2758` | `0.2404` | `0.3235` | `326.80 px` | `23.1 FPS` |
| 4 | **Boundary-Aware 3-Class Attention** | 512 | `0.6757` | `0.7792` | `0.2769` | `0.3506` | `0.2288` | `250.54 px` | `18.4 FPS` |
| 5 | **Hierarchical Cascade (FleXray Gate)** | 512+ | — | **`0.8350`** | `0.1239` | `0.1491` | **`0.5791`** | `309.13 px` | `10.5 FPS` |

---

## Repository Structure

```text
├── attention_unet.py                  # Attention U-Net with additive spatial Attention Gates
├── unet_model.py                      # Standard symmetric U-Net baseline
├── fracatlas_dataset.py               # Binary fracture PyTorch Dataset (CLAHE + augmentations)
├── fracatlas_3class_dataset.py        # 3-class PyTorch Dataset (Background / Bone / Fracture)
├── generate_all_bone_masks.py         # Coordinate-aligned FleXray bone & 3-class mask generator
├── hierarchical_multiclass.py         # Stage 5 Two-Stage FleXray + Boundary U-Net cascade
├── predict.py                         # Single-image inference CLI (outputs 4-panel diagnostic strip)
├── train_unet.py                      # Binary Stage 1: Baseline U-Net (256)
├── train_attention_unet.py            # Binary Stage 2 & 3: Attention U-Net (256 / 512)
├── train_boundary_unet.py             # Binary Stage 4: Boundary-Aware Attention U-Net (512)
├── train_3class_baseline_unet.py      # 3-Class Stage 1: Baseline U-Net (256)
├── train_3class_attention_unet.py     # 3-Class Stage 2: Attention U-Net + Focal Tversky (256)
├── train_3class_attention_unet_512.py # 3-Class Stage 3: High-Res Attention U-Net (512)
├── train_3class_boundary_unet_512.py  # 3-Class Stage 4: Boundary-Aware Attention U-Net (512)
├── prepare_figures.py                 # Generates publication Figures 1–8 in figures/
├── generate_combined_visualizations.py# Generates 5-panel dataset diagnostic strips
├── test_flexray_bones.py              # Benchmarks FleXray zero-shot bone segmentation
├── samples/                           # Curated sample X-rays (inputs/) and predictions (outputs/)
├── figures/                           # Publication-grade architecture, SDM, and curve figures
└── requirements.txt                   # Python dependencies
```

---

## Quickstart

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run Single-Image Inference
Run inference on any sample X-ray using [`predict.py`](predict.py) (requires trained weights in `checkpoints/`):

```bash
# Boundary-Aware 3-Class Attention U-Net (512x512)
python predict.py --image samples/inputs/IMG0003298.jpg --mode 3class_boundary --out out_3298.png

# High-Recall 3-Class Attention U-Net (256x256)
python predict.py --image samples/inputs/IMG0003374.jpg --mode 3class_attention --out out_3374.png

# Stage 5 Hierarchical Cascade (FleXray Bone Gate + Boundary U-Net 512)
python predict.py --image samples/inputs/IMG0003397.jpg --mode cascade --out out_3397.png
```

### 3. Training & Evaluation
```bash
# Generate coordinate-aligned 3-class masks from FracAtlas + FleXray
python generate_all_bone_masks.py

# Train Stage 4 Boundary-Aware 3-Class Attention U-Net (512x512, <2.3 GB VRAM)
python train_3class_boundary_unet_512.py --epochs 20 --batch_size 2 --grad_accum 2 --img_size 512 --boundary_weight 0.3

# Evaluate on the 63-image unseen test split
python train_3class_boundary_unet_512.py --evaluate_only --checkpoint_path checkpoints/best_3class_boundary_unet_512.pth --img_size 512 --batch_size 2
```

---

## References
- **U-Net:** Ronneberger et al., *MICCAI 2015*
- **Attention U-Net:** Oktay et al., *MIDL 2018*
- **Focal Tversky Loss:** Abraham & Khan, *IEEE ISBI 2019*
- **Boundary Loss (SDM):** Kervadec et al., *Medical Image Analysis 2021*
- **FleXray:** Butoi et al. (MIT CSAIL), *2024*
- **FracAtlas:** Kabir et al., *Scientific Data 2022*
