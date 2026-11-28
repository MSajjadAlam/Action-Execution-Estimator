# Action Execution Estimator

<p align="center">
  <img src="docs/assets/social_preview.png" alt="Action Execution Estimator Social Preview" width="100%">
</p>

**Real-Time Surface EMG-Based Hand Motor Decoding, Continuous Force/Intensity Estimation, and Kinematic Execution Phase Tracking**

[![Author](https://img.shields.io/badge/GitHub-MSajjadAlam-181717?style=flat-square&logo=github)](https://github.com/MSajjadAlam/)
[![Dataset](https://img.shields.io/badge/Dataset-Sattari%20et%20al.%202025%20(1000%20Hz)-0284c7?style=flat-square)](https://doi.org/10.6084/m9.figshare.26045929)
[![Framework](https://img.shields.io/badge/PyTorch-Dual--Stream%20CNN%2BGRU-ee4c2c?style=flat-square&logo=pytorch)](https://pytorch.org/)

---

## Overview

**Action Execution Estimator** is an end-to-end neuromuscular decoding pipeline designed to translate non-invasive forearm surface electromyography (sEMG) into **continuous contraction intensity trajectories** ($\hat{f}_t \in [0, 1]$) and **discrete kinematic execution phases** (`Rest`, `Onset`, `Hold`, `Release`) in real time.

Built around the multi-subject forearm sEMG benchmark by **Sattari et al. (2025)**, the framework bridges raw physiological muscle activation from three targeted forearm muscles—**Abductor Pollicis Longus (APL)**, **Extensor Digitorum (ED)**, and **Flexor Digitorum Superficialis (FDS)**—with a causal dual-stream deep neural network operating on **100 ms sliding windows** at a **10 ms step size (100 Hz control rate)**.

---

## Documentation Suite

Full technical specifications, signal processing formulas, interpretability analyses, and evaluation protocols are available in the `docs/` directory:

| Document | Title | Summary |
| :--- | :--- | :--- |
| **[01_data_preparation.pdf](docs/01_data_preparation.pdf)** | **Data Preparation & Signal Processing** | `.mat` ingestion, 20–450 Hz band-pass & 50 Hz notch filtering, 100 ms windowing, Hudgins TD features, and kinematic target synthesis (`T1–T4`). |
| **[02_model_summary.pdf](docs/02_model_summary.pdf)** | **Model Summary & Architecture** | Dual-stream Multi-Scale 1D-CNN + TD-MLP + Causal GRU architecture, composite multi-task loss function, and real-time latency budget. |
| **[03_model_visualization.pdf](docs/03_model_visualization.pdf)** | **Model Visualization & Interpretability** | System architecture schematics, time-aligned trajectory overlays, latent GRU manifold geometry, and muscle-channel saliency maps. |
| **[04_result_explanation_and_evaluations.pdf](docs/04_result_explanation_and_evaluations.pdf)** | **Result Explanation & Evaluations** | Intra-subject, LOSO, and cross-session benchmark metrics (`NRMSE`, $R^2$, `Pearson r`, `Macro-F1`, `Timing MAE`) and failure-mode taxonomy. |

---

## Repository Structure

```text
action-execution-estimator/
├── README.md
├── .gitignore
├── requirements.txt
├── docs/
│   ├── 01_data_preparation.pdf
│   ├── 02_model_summary.pdf
│   ├── 03_model_visualization.pdf
│   ├── 04_result_explanation_and_evaluations.pdf
│   └── assets/
│       ├── social_preview.png          # GitHub repository social preview banner (1456x720)
│       └── model_architecture.png      # Dual-stream neural network diagram
└── notebooks/
    └── short2_hand.ipynb               # Training, early stopping, and evaluation workflow
```

---

## Dataset & Physiological Signal Pipeline

The pipeline processes the **Sattari et al. (2025)** forearm sEMG dataset (`DOI: 10.6084/m9.figshare.26045929`):

* **Cohort & Protocol:** 12 healthy participants (with longitudinal repeat sessions for Subjects 11 and 12), performing **9 distinct hand motions** across **20 repetitions** per motion (180 trials per session).
* **Hand Motions:** `Fist`, `Fist_Powered`, `All_Fingers_Extension`, `Pinch`, `Thumb_Flexion`, `Abduction`, `V_Sign`, `Point`, and `Thumbs_Up`.
* **Muscles & Acquisition (1000 Hz, 8.0 s / 8000 samples per trial):**
  * `m1`: **Abductor Pollicis Longus (APL)** — thumb abduction and stabilization
  * `m2`: **Extensor Digitorum (ED)** — finger and wrist extension
  * `m3`: **Flexor Digitorum Superficialis (FDS)** — multi-digit flexion and grip force generation
* **Kinematic Timestamps (`T`):** Video-synchronized event markers (`T1`: Rest-to-Action Transition, `T2`: Action Onset, `T3`: Action Offset, `T4`: Return to Rest) used to generate ground-truth phase labels and cosine-tapered force/intensity trajectories.

---

## Model Architecture

<p align="center">
  <img src="docs/assets/model_architecture.png" alt="Action Execution Estimator Dual-Stream Architecture" width="90%">
</p>

Each causal $100 \times 3$ sEMG window (100 ms at 1000 Hz) is processed simultaneously through two complementary branches before temporal state integration:

1. **Multi-Scale 1D-CNN Stream:** Parallel `Conv1d` filters with kernel sizes $k \in \{3, 7, 15\}$ capture fast motor-unit action potential (MUAP) spikes (3 ms), intermediate burst morphology (7 ms), and low-frequency envelope modulation (15 ms), followed by concatenation, `BatchNorm1d`, `GELU`, and `AdaptiveAvgPool1d`.
2. **Time-Domain Feature MLP Stream:** Extracts 5 classical myoelectric descriptors per channel—**MAV**, **RMS**, **Waveform Length (WL)**, **Zero Crossings (ZC)**, and **Slope Sign Changes (SSC)** (15 features total)—and projects them via a `15 -> 64` MLP with `LayerNorm` and `GELU`.
3. **Causal GRU & Dual Output Heads:** Fused representations enter a unidirectional **Causal GRU (128 hidden units)** that outputs:
   * **Continuous Force Head:** $\hat{f}_t \in [0, 1]$ via Sigmoid activation.
   * **Execution Phase Head:** 4-class Softmax probabilities over `Rest`, `Onset`, `Hold`, and `Release`.

### Composite Training Objective

$$\mathcal{L}_{\text{total}} = \lambda_f \mathcal{L}_{\text{Huber}}(\hat{f}_t, f_t) + \lambda_d \mathcal{L}_{\text{MSE}}(\Delta \hat{f}_t, \Delta f_t) + \lambda_p \mathcal{L}_{\text{CE}}(\hat{p}_t, p_t)$$

with $\lambda_f = 1.0$, $\lambda_d = 0.25$ (temporal smoothness regularization), and $\lambda_p = 0.50$.

---

## Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/MSajjadAlam/action-execution-estimator.git
cd action-execution-estimator

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch the training & evaluation notebook
jupyter notebook notebooks/short2_hand.ipynb
```

### Setting the GitHub Social Preview

1. Navigate to your repository on GitHub: **Settings** $\rightarrow$ **General** $\rightarrow$ **Social preview**.
2. Click **Edit** $\rightarrow$ **Upload an image...** and select `docs/assets/social_preview.png` (`1456 × 720 px`, exceeding GitHub's recommended `1280 × 640 px` resolution).

---

## Citation & References

If you use this architecture or documentation in your research, please cite the underlying dataset and this repository:

* Sattari, P., Ravanshid, D., & Nasiri, R. (2025). *Designing for Practicality: A Personalized and Adaptive Framework for Real-Time EMG-Based Hand Motor Decoding*. Journal of Neural Engineering / Figshare Dataset: `https://doi.org/10.6084/m9.figshare.26045929`.
* Alamdar, M. S. *Action Execution Estimator: Dual-Stream Hybrid sEMG Force & Phase Decoding*. GitHub: [https://github.com/MSajjadAlam/](https://github.com/MSajjadAlam/).
