# Transparency in Quantum-Based Fraud Detection

A dual-framework (**PennyLane** & **Qiskit**) Quantum Machine Learning (QML) and Explainable AI (XAI) decision-support pipeline for financial fraud detection under extreme class imbalance.

This framework pairs **Quantum Support Vector Machines (QSVM)** (2-repetition $ZZ$-Feature Map accelerated with balanced Nyström landmarks) and **Variational Quantum Classifiers (VQC)** with a **Multi-Dimensional Trust Engine**, **KernelSHAP explanations**, and a **3-Tier Operational Risk Engine** for human-in-the-loop governance.

---

## Repository Structure

```text
├── final test credit card/                    # PennyLane 5-run pipeline & metrics (ULB Credit Card)
│   ├── Pennylane_CC_5Run.ipynb
│   └── *.csv                                  # 5-run benchmark, SHAP, noise & risk engine outputs
├── final test vehicle insurance/              # PennyLane 5-run pipeline & metrics (Vehicle Insurance)
│   ├── Pennylane_Vehicle_5Run.ipynb
│   └── *.csv
├── kashish credit card/                       # Qiskit cross-framework pipeline & metrics (Credit Card)
│   ├── Qiskit_CC_5Run.ipynb
│   └── *.csv
├── kashish Vehicle insurance/                 # Qiskit cross-framework pipeline & metrics (Vehicle Insurance)
│   ├── Qiskit_Vehicle_5Run.ipynb
│   ├── Qiskit_Vehicle_5Run.html               # Pre-rendered browser report
│   └── vehicle_qiskit_teammate_comparable_outputs/*.csv
├── IPD SEM V report.pdf                       # Compiled Semester V technical report
├── ipd_report.docx                            # Editable Semester V report source
├── ipd_presentation.pptx                      # Final presentation deck (23 slides)
├── ipd_presentation_with_MI_scores.pptx       # Presentation deck with Mutual Information visuals
├── IPD Final Presentation.docx                # Slide outline & speaker notes
├── IPD_Presentation_Speaking_Script_and_Defense_Guide.md
├── requirements.txt                           # Pinned Python & quantum library versions
└── .gitignore                                 # Excludes large raw CSVs and backup files
```

---

## Key Architecture & Methodology

1. **Leakage-Safe Preprocessing:** Strict 70% Train / 15% Validation / 15% Test split. All scalers, categorical encoders, and Mutual Information + Quantum Kernel-Target Alignment selectors are fitted strictly on training data, mapping features to $[0, \pi]$ to avoid $2\pi$ Bloch-sphere aliasing.
2. **Dynamic Qubit Selection:** Automatically evaluates 4-, 6-, and 8-qubit architectures on Validation **PR-AUC** and locks the optimal circuit width (`6Q` on Credit Card, `4Q` on Vehicle Insurance in PennyLane / `6Q` in Qiskit) to avoid kernel concentration and barren plateaus.
3. **Dual Quantum Branches:**
   - **QSVM:** $ZZ$-Feature Map with $m = 100$ balanced Nyström landmarks (50 fraud + 50 legitimate) and C-SVC optimization.
   - **VQC:** Parameterized $R_y$ + circular CNOT ansatz trained across 100 Adam epochs with balanced mini-batches (`25 + 25`).
4. **Calibrated Adaptive Fusion & Safety Gate:** Optimizes convex fusion weight $w \in [0, 1]$ strictly on Validation PR-AUC, with an inter-model divergence safety gate (`|p_qsvm - p_vqc| > 0.40`) that falls back to QSVM on high disagreement.
5. **Trust Engine, KernelSHAP & 3-Tier Risk Policy:** Combines Jensen-Shannon Divergence agreement, normalized Shannon entropy confidence, KernelSHAP consistency, behavioral anomaly distance, and Nyström geometric distance into a `0–100` Risk Score routing cases to **Auto-Approve**, **Monitor/Verify**, or **Manual Review**.

---

## 5-Run Seeded Benchmark Summary (`Mean ± Std`)

All experiments were evaluated across 5 fixed stochastic seeds (`[42, 101, 2024, 77, 999]`):

| Dataset | Framework | Winning Width | Best Model | PR-AUC | ROC-AUC | F1-Score | MCC |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Credit Card (ULB)** | PennyLane | 6Q | QSVM+VQC (Fused) | `0.8798 ± 0.0252` | `0.9631 ± 0.0075` | `0.8198 ± 0.0408` | `0.8006 ± 0.0471` |
| **Credit Card (ULB)** | PennyLane / Qiskit | 6Q | 6Q QSVM (Exact Parity) | `0.8794 ± 0.0251` | `0.9647 ± 0.0059` | `0.8181 ± 0.0396` | `0.7985 ± 0.0456` |
| **Vehicle Insurance** | PennyLane | 4Q | 4Q QSVM / Fused | `0.4977 ± 0.0323` | `0.7860 ± 0.0142` | `0.6177 ± 0.0080` | `0.4690 ± 0.0122` |
| **Vehicle Insurance** | Qiskit | 6Q | QSVM+VQC (Fused) | `0.4665 ± 0.0248` | `0.7336 ± 0.0077` | `0.5480 ± 0.0110` | `0.3384 ± 0.0174` |

---

## Setup & Reproducibility

### 1. Install Dependencies
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate  |  Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Download Raw Datasets (Not Tracked in Git)
Raw dataset CSVs are excluded from version control due to size (`creditcard.csv` is ~144 MB). Download them from Kaggle and place copies inside the corresponding experiment folders:
* **Credit Card Fraud Detection (ULB Machine Learning Group):** `creditcard.csv` $\rightarrow$ place in `final test credit card/` and `kashish credit card/`
* **Vehicle Insurance Claim Fraud (`fraud_oracle.csv`):** $\rightarrow$ place in `final test vehicle insurance/` and `kashish Vehicle insurance/`

### 3. Inspect or Run Notebooks
All `.ipynb` notebooks include pre-executed outputs, plots, and verification checks (`Cell 27` & `Cell 28`). Open them in Jupyter/VS Code, or view `kashish Vehicle insurance/Qiskit_Vehicle_5Run.html` directly in a browser.

---

## Planned Extensions (Semester VI)
- Formal statistical hypothesis testing (Wilcoxon / paired t-test, Friedman test, Levene's test) across seed-wise outputs.
- Matched external classical baselines (Random Forest, Classical SVM, LightGBM) and VQC class-weighted loss tuning.
- Trust Score weight tuning, Expected Calibration Error (ECE) analysis, and KernelSHAP perturbation stability ablations.
- Gate/readout quantum noise channel simulations, optional real-QPU subset validation, and an interactive fraud-analyst decision dashboard.
