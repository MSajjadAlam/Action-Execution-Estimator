<div align="center">
  <img src="docs/assets/social_preview.png" alt="Action Execution Estimator — Real-time EMG-Based Hand Motor Decoding" width="100%" />

  # Action Execution Estimator
  **Continuous EMG-to-Hand Force Pattern Estimation & Kinematic Phase Decoding Framework**

  [![Author](https://img.shields.io/badge/Author-MSajjadAlam-181717?logo=github)](https://github.com/MSajjadAlam/)
  [![Dataset DOI](https://img.shields.io/badge/Dataset-10.6084%2Fm9.figshare.26045929-0f4c81)](https://doi.org/10.6084/m9.figshare.26045929)
  [![Reference Paper](https://img.shields.io/badge/IOP%20JNE-10.1088%2F1741--2552%2Fadbfbf-0f766e)](https://doi.org/10.1088/1741-2552/adbfbf)
  [![License: MIT](https://img.shields.io/badge/License-MIT-4338ca.svg)](LICENSE)
</div>

---

## Overview

The **Action Execution Estimator** is a lightweight, real-time deep learning and signal-processing pipeline designed to decode multi-channel forearm surface electromyography (sEMG) signals into **continuous hand force intensity trajectories** ($\hat{y}_{\text{force}}(t) \in [0, 1]$), **9-class hand motion probabilities**, and **kinematic execution phases** (`Rest`, `Onset`, `Hold`, `Release`).

Built upon the forearm sEMG benchmark dataset published by Sattari et al. (*Journal of Neural Engineering*, 2025), this framework bridges the gap between discrete gesture recognition and proportional force control—explicitly separating low-force isometric contractions (`Fist`) from high-force power grasps (`Fist_Powered`) while maintaining sub-millisecond inference latency for prosthetic and human-machine interface applications.

---

## Technical Documentation Suite (PDF Reports)

All four architectural, mathematical, and experimental pillars of this repository are available as standalone technical reports inside the [`/docs`](docs/) directory:

| Document | Title | Core Topics Covered |
| :--- | :--- | :--- |
| **[01. Data Preparation](docs/01_data_preparation.pdf)** | *Data Preparation & Signal Processing Pipeline* | `.mat` trial ingestion ($1000\text{ Hz}$), anatomical mapping (`m1`: APL, `m2`: ED, `m3`: FDS), $20\text{–}450\text{ Hz}$ band-pass & $50\text{ Hz}$ notch filtering, $100\text{ ms}$ sliding-window segmentation, time-domain features, and kinematic timestamp (`T[1..4]`) force-target synthesis. |
| **[02. Model Summary](docs/02_model_summary.pdf)** | *Model Summary & Architecture Specification* | Dual-Stream Multi-Scale 1D-CNN + TD-MLP + Causal GRU specification, layer-by-layer tensor dimensions, 4-term composite Huber/derivative/phase loss function, transition-state rest gating, and embedded latency footprint (`~168.4K` parameters). |
| **[03. Model Visualization](docs/03_model_visualization.pdf)** | *Model Visualization & Feature Interpretability* | End-to-end tensor flow topology, diagnostic plotting suite (`force_trajectory.png`, `channel_saliency.png`, `latent_manifold.png`, `drift_degradation.png`), and gradient-weighted muscle attribution across APL, ED, and FDS. |
| **[04. Result Evaluations](docs/04_result_explanation_and_evaluations.pdf)** | *Result Explanation & Comprehensive Evaluations* | Mathematical definitions of NRMSE, $R^2$, Pearson $r$, Phase MAE, and Intra-Session Drift ($\Delta_{1\to 20}$); chrono-sequential vs. inter-session/LOSO validation matrices; biomechanical interpretation; and failure-mode mitigations. |

---

## 1. Dataset & Signal Processing Pipeline

The framework processes raw 8-second sEMG trials acquired via a Myon 320 wireless system at **$f_s = 1000\text{ Hz}$** across **12 healthy subjects**, **9 hand motions**, and **20 chronological repetitions per session** (with two independent sessions for Subjects 11 and 12):

* **Muscle Channel Mapping:**
  * `m1` ($8000 \times 1$): **Abductor Pollicis Longus (APL)** — thumb abduction & opposition force.
  * `m2` ($8000 \times 1$): **Extensor Digitorum (ED)** — finger extension & antagonist braking during release.
  * `m3` ($8000 \times 1$): **Flexor Digitorum Superficialis (FDS)** — primary grip & flexion force agonist.
  * `T[1..4]` ($4 \times 1$): Video-verified kinematic timestamps anchoring `Baseline Rest` ($t < T_1$), `Ramp-Up Onset` ($T_1 \le t < T_2$), `Action Hold` ($T_2 \le t \le T_3$), and `Release` ($T_3 < t \le T_4$).
* **Conditioning & Dual-Stream Windowing:**
  * Zero-phase 4th-order Butterworth band-pass filter ($20\text{–}450\text{ Hz}$), $50\text{ Hz}$ IIR notch filter ($Q = 35$), and $100\text{ ms}$ sliding windows ($W = 100$ samples, $20\text{ ms}$ stride).
  * Extracts both raw Z-score normalized temporal tensors ($X_{\text{raw}} \in \mathbb{R}^{3 \times 100}$) and 18 handcrafted time-domain features ($X_{\text{td}} \in \mathbb{R}^{18}$: MAV, RMS, WL, ZC, SSC, IEMG).
* **Chrono-Sequential Splitting:** Repetitions $r \in \{1..20\}$ are partitioned chronologically ($r=1..12$ train, $r=13..15$ validation, $r=16..20$ test) to prevent window-overlap leakage and faithfully measure intra-session muscle fatigue and electrode impedance drift.

---

## 2. Model Architecture

<div align="center">
  <img src="docs/assets/model_architecture.png" alt="Action Execution Estimator Dual-Stream Hybrid Architecture" width="90%" />
</div>

The **Action Execution Estimator** (~168,400 parameters, ~658 KB FP32, `< 1.8 ms` CPU inference per window) fuses spatial-temporal convolutional representations with handcrafted neuromuscular descriptors:

1. **Stream A (Multi-Scale 1D-CNN + SE Attention):** Parallel dilated 1D convolutions ($k \in \{3, 7, 15\}$) capture both fast motor unit action potential spikes ($3\text{–}7\text{ ms}$) and slower firing-rate bursts ($15\text{–}30\text{ ms}$), weighted by Squeeze-and-Excitation channel attention.
2. **Stream B (Time-Domain MLP):** Projects the 18 neuromuscular features via `LayerNorm -> Linear -> GELU` to anchor amplitude invariance across subjects and sessions.
3. **Causal GRU Sequence Neck:** A 2-layer unidirectional GRU ($H = 128$, dropout $0.2$) tracks force accumulation and release hysteresis strictly causally without future look-ahead.
4. **Multi-Task Output Heads & Composite Loss:**
   $$\mathcal{L}_{\text{total}} = \lambda_1 \mathcal{L}_{\text{Huber}}(\hat{y}_{\text{force}}, y_{\text{force}}) + \lambda_2 \mathcal{L}_{\text{deriv}}(\Delta \hat{y}_{\text{force}}, \Delta y_{\text{force}}) + \lambda_3 \mathcal{L}_{\text{CE}}(\hat{y}_{\text{cls}}, y_{\text{cls}}) + \lambda_4 \mathcal{L}_{\text{CE}}(\hat{y}_{\text{phase}}, y_{\text{phase}})$$
   with transition-state rest gating clamping force output to zero whenever $P(\text{Rest}) > 0.85$.

---

## 3. Evaluation Protocol & Metrics

Performance is benchmarked in [`src/evaluation/metrics.py`](src/evaluation/metrics.py) across five complementary metrics:

* **Normalized Root Mean Square Error ($\text{NRMSE}\%$):** $100 \times \frac{\sqrt{\frac{1}{N}\sum_{t=1}^{N}(\hat{y}_t - y_t)^2}}{y_{\max} - y_{\min}}$
* **Coefficient of Determination ($R^2$):** $1 - \frac{\sum (\hat{y}_t - y_t)^2}{\sum (y_t - \bar{y})^2}$
* **Pearson Correlation ($r$):** $\frac{\text{cov}(\hat{y}, y)}{\sigma_{\hat{y}}\sigma_y}$
* **Kinematic Phase Boundary MAE ($\text{ms}$):** $|\hat{T}_k - T_k|$ for $k \in \{1, 2, 3, 4\}$
* **Intra-Session Drift ($\Delta_{1\to 20}$):** $\text{Metric}(r \in 16..20) - \text{Metric}(r \in 1..5)$

### Experimental Validation Matrix

| Validation Regime | Split Protocol | NRMSE (%) | $R^2$ | Pearson $r$ | Phase MAE (ms) | Cls Acc (%) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Chrono-Sequential (Static)** | Train $r=1..12$, Test $r=16..20$ | `[Run Log]` | `[Run Log]` | `[Run Log]` | `[Run Log]` | `[Run Log]` |
| **2. Chrono-Sequential (Adaptive)** | Unsupervised BN/LayerNorm EMA | `[Run Log]` | `[Run Log]` | `[Run Log]` | `[Run Log]` | `[Run Log]` |
| **3. Inter-Session Transfer** | Subjects 11 & 12 ($\text{Session } 1 \to 2$) | `[Run Log]` | `[Run Log]` | `[Run Log]` | `[Run Log]` | `[Run Log]` |
| **4. Cross-Subject (LOSO)** | Leave-One-Subject-Out ($N=12$) | `[Run Log]` | `[Run Log]` | `[Run Log]` | `[Run Log]` | `[Run Log]` |

---

## 4. Repository Structure

```text
action-execution-estimator/
├── docs/
│   ├── assets/
│   │   ├── social_preview.png                         # GitHub Social Preview banner (1280x640)
│   │   └── model_architecture.png                     # Dual-Stream Hybrid Architecture diagram
│   ├── 01_data_preparation.pdf                        # Signal conditioning, windowing & target synthesis
│   ├── 02_model_summary.pdf                           # Network architecture, loss & latency specs
│   ├── 03_model_visualization.pdf                     # Tensor flow, saliency & manifold interpretability
│   └── 04_result_explanation_and_evaluations.pdf      # Evaluation protocol, metrics & error analysis
├── src/
│   ├── data/
│   │   ├── loader.py                                  # .mat parser for m1, m2, m3 & T[1..4]
│   │   ├── preprocessing.py                           # Band-pass/notch filtering & 100 ms windowing
│   │   └── target_synthesis.py                        # Force envelope & kinematic phase target generator
│   ├── models/
│   │   ├── estimator.py                               # Action Execution Estimator PyTorch module
│   │   └── losses.py                                  # Composite Huber + temporal smoothness loss
│   ├── evaluation/
│   │   ├── metrics.py                                 # NRMSE, R2, Pearson r, Phase MAE & Drift metrics
│   │   └── visualize.py                               # Trajectory, saliency & UMAP latent plotting
│   └── train.py                                       # Chrono-sequential & LOSO training entry point
├── configs/
│   └── default_config.yaml
├── requirements.txt
└── README.md
```

---

## 5. Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/MSajjadAlam/action-execution-estimator.git
cd action-execution-estimator

# 2. Install dependencies
pip install -r requirements.txt

# 3. Preprocess raw .mat trials (20-450 Hz bandpass, 50 Hz notch, 100 ms windows)
python src/data/preprocessing.py --data_dir ./data/raw --out_dir ./data/processed --window_ms 100

# 4. Train the Action Execution Estimator
python src/train.py --config configs/default_config.yaml

# 5. Evaluate and generate diagnostic visualizations
python src/evaluation/metrics.py --checkpoint checkpoints/best_estimator.pt --save_json results/eval_summary.json
python src/evaluation/visualize.py --checkpoint checkpoints/best_estimator.pt --out_dir reports/figures
```

---

## Citation & Acknowledgments

If you use this codebase, architectural design, or documentation in your research, please cite the foundational dataset and study:

```bibtex
@article{sattari2025designing,
  title={Designing for practicality: a personalized and adaptive framework for real-time EMG-based hand motor decoding},
  author={Sattari, P. and Ravanshid, D. and Nasiri, R.},
  journal={Journal of Neural Engineering},
  volume={22},
  number={2},
  pages={026040},
  year={2025},
  doi={10.1088/1741-2552/adbfbf}
}
```

Maintained by **[@MSajjadAlam](https://github.com/MSajjadAlam/)**.
