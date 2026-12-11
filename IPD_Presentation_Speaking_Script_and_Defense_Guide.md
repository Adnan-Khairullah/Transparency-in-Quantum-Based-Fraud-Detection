# IPD Final Presentation: Master Technical Manual & Defense Guide
**Project:** Transparency in Quantum-Based Fraud Detection  
**Dual-Framework Pipeline:** PennyLane & Qiskit  
**Speakers:**
* **ADNAN** — Lead Speaker: PennyLane Backend, Quantum Circuits, Dynamic Qubit Selection, Mathematical Formulations, Adaptive Calibration
* **KASHISH** — Co-Speaker: Qiskit Backend, Statevector Primitives, Kernel Fidelity, Cross-Framework Benchmarking, Policy Verification  
**Presentation Architecture:** 23 Slides (Slide 16 Implementation, Slides 17–20 Empirical Results & Live Verification)

---

# Part 1: Master Guide to Project Evaluation Metrics

In fraud detection, evaluating machine learning and quantum models is fundamentally different from standard balanced classification problems. The extreme class imbalance (0.17% fraud in Credit Card, ~6% in Vehicle Insurance) makes conventional metrics like Accuracy deceptive. Below is the complete mathematical and operational guide to every metric used in this project, explaining what it is, its exact mathematical formula, why it is essential for fraud analytics, how it functions in our pipeline, and how to defend it before examiners.

---

### 1. PR-AUC (Precision-Recall Area Under the Curve) — PRIMARY OPTIMIZATION CRITERION
* **What It Is:** PR-AUC computes the area under the curve plotting Precision ($y$-axis) against Recall ($x$-axis) across all possible classification decision thresholds $\tau \in [0, 1]$. In Scikit-Learn, it is approximated via Average Precision (AP).
* **Mathematical Formula:**
  $$\text{PR-AUC} = \int_{0}^{1} \text{Precision}(R) \, dR \approx \sum_{k=1}^{K} (R_k - R_{k-1}) \cdot P_k$$
* **Why It Is Critical in Fraud:** In severe class imbalance, the negative class (legitimate transactions) vastly outnumbers the positive fraud class. Conventional ROC curves are easily inflated by millions of True Negatives. In contrast, PR-AUC focuses exclusively on the positive minority fraud class. A model cannot achieve a high PR-AUC by guessing the majority class; it must rank true frauds higher than false alarms across all cutoffs.
* **Role in Our Dual-Framework Project:** PR-AUC is our primary gating and optimization metric. In Cell 10, both PennyLane and Qiskit select the winning qubit width (4Q vs 6Q vs 8Q) strictly based on Validation PR-AUC. In Cell 15, the SVM regularization $C \in \{0.5, 1.0, 2.0\}$ and the convex fusion weight $w \in [0, 1]$ are selected by maximizing Validation PR-AUC.
* **Examiner Defense Script:**
  > *"We chose PR-AUC as our primary objective function because in our credit card benchmark, fraud represents only 0.17% of transactions. Under such extreme skew, false alarms incur high investigation costs and missed frauds cause direct capital loss. PR-AUC isolates the trade-off between false alarms and missed fraud without being deceptively inflated by the vast sea of true negatives."*

---

### 2. ROC-AUC (Receiver Operating Characteristic Area Under the Curve)
* **What It Is:** ROC-AUC measures the area under the curve plotting the True Positive Rate ($\text{TPR} = \text{Recall}$) against the False Positive Rate ($\text{FPR} = \frac{FP}{FP + TN}$) across all possible discrimination thresholds.
* **Mathematical Formula:**
  $$\text{ROC-AUC} = \int_{0}^{1} \text{TPR}(\text{FPR}) \, d(\text{FPR}) = P(S_{\text{fraud}} > S_{\text{legitimate}})$$
* **Why It Is Critical in Fraud:** ROC-AUC provides the probability that the model will assign a higher fraud risk score to a randomly chosen fraudulent transaction than to a randomly chosen legitimate transaction. 0.50 denotes random guessing; 1.00 denotes perfect ranking separation.
* **Role in Our Dual-Framework Project:** We report ROC-AUC alongside PR-AUC to prove that our quantum feature maps ($ZZ$-Feature Map) achieve superior global Hilbert-space separability (Credit Card QSVM: $0.9647 \pm 0.0059$).
* **Examiner Defense Script:**
  > *"While PR-AUC guides our operational threshold selection, ROC-AUC verifies the global rank-order discriminability of our quantum Hilbert space. A test ROC-AUC of 0.9647 proves that our quantum kernel assigns higher anomaly scores to fraudulent transactions in over 96.4% of pairwise comparisons."*

---

### 3. F1-Score — Harmonic Balance of Operational Detection
* **What It Is:** The harmonic mean of Precision and Recall calculated at a specific operational decision threshold $\tau^*$.
* **Mathematical Formula:**
  $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}} = \frac{2 \cdot TP}{2 \cdot TP + FP + FN}$$
* **Why It Is Critical in Fraud:** While AUC curves evaluate ranking across all thresholds, a bank or insurance carrier must execute a discrete decision at a single operational threshold: either approve the claim or flag it for investigation. The harmonic mean penalizes extreme imbalances, preventing a model with high recall but near-zero precision from being deployed.
* **Role in Our Dual-Framework Project:** Our validation pipeline sweeps $\tau$ across $[0.20, 0.80]$ in 31 steps to identify the threshold maximizing validation F1. This threshold is then frozen and applied to test data with zero leakage. Credit Card Fused reaches $F_1 = 0.8198$; Vehicle Insurance Fused reaches $F_1 = 0.5480$ (beating single QSVM at 0.4341).
* **Examiner Defense Script:**
  > *"F1-Score reflects our model's real-world operational health at the frozen deployment threshold. By tuning the threshold exclusively on validation data, our ensemble achieves an F1 of 0.8198 on credit card fraud without any test data contamination."*

---

### 4. Precision (Positive Predictive Value)
* **What It Is:** The proportion of transactions flagged as fraud that are genuinely fraudulent.
* **Mathematical Formula:** $\text{Precision} = \frac{TP}{TP + FP}$
* **Why It Is Critical in Fraud:** Low precision floods fraud operations teams with false alarms, exhausting investigative resources and alienating legitimate customers through declined cards. A precision of 85% means that out of 100 alerts, 85 are genuine frauds and only 15 are false positives.
* **Role in Our Dual-Framework Project:** QSVM maximizes precision through maximal-margin hyperplane separation in Hilbert space.
* **Examiner Defense Script:**
  > *"High precision directly minimizes bank operational overhead by eliminating false alarms and preserving customer trust."*

---

### 5. Recall / Sensitivity (True Positive Rate)
* **What It Is:** The proportion of actual fraudulent transactions that the model successfully catches.
* **Mathematical Formula:** $\text{Recall} = \frac{TP}{TP + FN}$
* **Why It Is Critical in Fraud:** Recall directly determines financial loss mitigation. If 100 fraudulent transactions occur and the model identifies 80, the recall is 80%, meaning 20 frauds escaped to cause direct write-offs.
* **Role in Our Dual-Framework Project:** Recall is balanced against precision through our validation threshold optimization.
* **Examiner Defense Script:**
  > *"Recall measures stolen capital recovery. Our calibrated ensemble ensures recall remains above 75-80% without destroying precision."*

---

### 6. MCC (Matthews Correlation Coefficient) — Most Rigorous Single Metric
* **What It Is:** A correlation coefficient between observed and predicted binary classifications, incorporating all four quadrants of the confusion matrix ($TP, TN, FP, FN$).
* **Mathematical Formula:**
  $$\text{MCC} = \frac{TP \cdot TN - FP \cdot FN}{\sqrt{(TP + FP)(TP + FN)(TN + FP)(TN + FN)}} \in [-1, +1]$$
* **Why It Is Critical in Fraud:** MCC is recognized by statistical literature (Chicco & Jurman, 2020) as the most robust binary classification metric on imbalanced datasets. Unlike F1 (which ignores True Negatives), MCC only generates a high positive score if the model performs well on positives, negatives, and suppresses both error types.
* **Role in Our Dual-Framework Project:** Reported across all benchmark tables (Slide 17 & Slide 19). In Vehicle Insurance, ensemble fusion boosts MCC from 0.2698 (single QSVM) to **0.3384** (Fused), verifying true statistical enhancement across all confusion quadrants.
* **Examiner Defense Script:**
  > *"MCC evaluates all four confusion matrix quadrants simultaneously. Our ensemble gain in MCC proves that our quantum fusion genuinely improves discriminative power rather than trading false positives for false negatives."*

---

### 7. Accuracy & The 'Accuracy Paradox'
* **What It Is:** The proportion of total correct predictions over total samples: $\text{Accuracy} = \frac{TP + TN}{N}$.
* **Why It Is Critical in Fraud:** In imbalanced fraud data, Accuracy is completely misleading. In the ULB dataset (284,807 transactions with 492 frauds), a trivial dummy model that predicts 'Legitimate' for every transaction achieves **99.83% accuracy**, yet catches zero fraud and recovers zero stolen dollars.
* **Role in Our Dual-Framework Project:** We deliberately avoid optimizing for accuracy. On our controlled evaluation sets (500 samples: 100 frauds + 400 legit), our QSVM achieves 96.20% accuracy alongside an 81.8% F1-score and 88% PR-AUC.
* **Examiner Defense Script:**
  > *"If asked why our accuracy is 96.2% instead of 99.8%, our answer is: A dummy model has 99.83% accuracy but zero commercial value. Our 96.2% accuracy is evaluated on a fraud-enriched test pool with an 81.8% F1-score, actively intercepting real fraud."*

---

### 8. KernelSHAP Consistency (Explainability Alignment)
* **What It Is:** The cosine similarity between local Shapley feature attribution vectors computed for QSVM and VQC on the same test sample.
* **Mathematical Formula:**
  $$\text{Consistency}(\phi_{\text{qsvm}}, \phi_{\text{vqc}}) = \frac{\phi_{\text{qsvm}} \cdot \phi_{\text{vqc}}}{\|\phi_{\text{qsvm}}\|_2 \cdot \|\phi_{\text{vqc}}\|_2}$$
* **Why It Is Critical in Fraud:** In high-stakes fraud detection, two models agreeing on a final label while relying on contradictory feature justifications indicates model instability and undermines trust. KernelSHAP consistency verifies that both quantum architectures identify the same underlying risk drivers (e.g., $V_{14}, V_{12}$).
* **Role in Our Dual-Framework Project:** Integrated as a 20% weight in the Multi-Dimensional Trust Score (Slide 16 / Slide 18 / Slide 20).
* **Examiner Defense Script:**
  > *"KernelSHAP consistency verifies that both quantum models converge on identical feature rationales, satisfying explainability mandates under EU AI Act Article 13."*

---

### 9. Jensen-Shannon Divergence Agreement Score
* **What It Is:** A symmetric, bounded $[0, 1]$ metric measuring the statistical divergence between the predicted probability distributions of QSVM and VQC.
* **Mathematical Formula:**
  $$\text{JSD}(P \parallel Q) = \frac{1}{2} D_{\text{KL}}(P \parallel M) + \frac{1}{2} D_{\text{KL}}(Q \parallel M), \quad M = \frac{1}{2}(P + Q)$$
  $$\text{Agreement Score} = 1.0 - \sqrt{\text{JSD}(P \parallel Q)}$$
* **Why It Is Critical in Fraud:** Unlike simple absolute difference $|p_{\text{qsvm}} - p_{\text{vqc}}|$, JSD operates on true probability distributions and satisfies mathematical metric properties. It forms the core divergence sensor in our Adaptive Safety Gate.
* **Role in Our Dual-Framework Project:** Integrated as a 25% weight in the Trust Engine. Divergence triggers emergency fallback to QSVM.
* **Examiner Defense Script:**
  > *"JSD provides a mathematically rigorous divergence metric that detects when the VQC loses calibration, automatically triggering our safety gate."*

---

### 10. Multi-Dimensional Trust Score & 3-Tier Risk Score (0–100)
* **What It Is:** A composite governance index combining 5 orthogonal confidence and geometry metrics into a 0-100 risk rating.
* **Mathematical Formula:**
  $$\text{Trust} = 0.25 \cdot \text{Agreement} + 0.25 \cdot \text{Confidence} + 0.20 \cdot \text{Consistency} + 0.15 \cdot \text{BehavDist} + 0.15 \cdot \text{GeomDist}$$
  $$\text{Risk Score} = 100 \cdot \left[ 0.60 \cdot p_{\text{fused}} + 0.25 \cdot (1.0 - \text{Trust}) + 0.15 \cdot \text{BehavAnom} \right]$$
* **Why It Is Critical in Fraud:** Enables regulatory compliance under financial governance frameworks by providing actionable decision tiers:
  * **Tier 1 (<35):** Automated Approval / Low Risk.
  * **Tier 2 (35–65):** Human-in-the-Loop Manual Review.
  * **Tier 3 (>65):** Immediate Block / Critical Alert.
* **Role in Our Dual-Framework Project:** Evaluated live on Sample #541 (Credit Card: Risk 64.39 $\rightarrow$ Manual Review) and Claim #218 (Vehicle: Risk 21.82 $\rightarrow$ Auto Approval).
* **Examiner Defense Script:**
  > *"Our Trust and Risk scores transform raw quantum probabilities into compliant, auditable enterprise governance tiers with automated human-in-the-loop routing."*

---

# Part 2: The Master 'Whys & Hows' Technical Encyclopedia

---

### Module A: Data Preprocessing & Quantum Feature Mapping

#### How is classical tabular data encoded into quantum states?
Continuous classical tabular attributes are first normalized to angles $\theta_j \in [0, \pi]$ using training-fitted `MinMaxScaler`. These angles are passed into a 2-repetition $ZZ$-Feature Map circuit. First, Hadamard gates place all $n$ qubits into an equal superposition: $|0\rangle^{\otimes n} \rightarrow |+\rangle^{\otimes n}$. Next, single-qubit phase rotations $R_z(2\theta_j)$ encode individual attributes. Finally, two-qubit entangling gates $R_{zz}(2(\pi - \theta_j)(\pi - \theta_k)) = \text{CNOT} \times R_z(2\phi_{jk}) \times \text{CNOT}$ introduce pairwise non-linear feature interactions.

#### Why normalize features strictly to $[0, \pi]$ instead of $[0, 2\pi]$ or $[-1, 1]$?
Single-qubit quantum rotation operators $R_z(\theta)$ and $R_y(\theta)$ are $2\pi$-periodic (functions of $\cos(\theta/2)$ and $\sin(\theta/2)$). If normalized to $[0, 2\pi]$, the value $0$ and $2\pi$ would map to the identical quantum state on the Bloch sphere, creating state aliasing. Restricting normalization strictly to $[0, \pi]$ guarantees a strictly bijective (one-to-one) mapping where minimum values map to $|0\rangle$ and maximum values map to $|1\rangle$ without wrap-around ambiguity.

#### Why use Mutual Information (MI) instead of PCA or Variance Threshold for feature selection?
Fraud signatures in tabular data exhibit highly non-linear, multi-modal relationships that linear techniques like PCA or Variance Threshold miss. PCA creates orthogonal linear combinations that obscure local feature interpretations. Mutual Information measures non-linear statistical dependence: $I(X_j; Y) = \sum P(x, y) \log \frac{P(x,y)}{P(x)P(y)}$. In Credit Card, MI isolated $V_{14}, V_{12}, V_4, V_{10}, V_{17}, V_{11}$ as carrying peak fraud information; in Vehicle Insurance, MI identified `PolicyType`, `VehicleCategory`, `BasePolicy`, and `Fault` as carrying over 68% of total discriminative information.

#### Why Angle Encoding instead of Amplitude Encoding?
Amplitude encoding represents $2^n$ numbers in $n$ qubits, which sounds mathematically attractive. However, preparing an arbitrary quantum state vector requires an exponential number of CNOT gates ($\mathcal{O}(2^n)$ circuit depth). On NISQ devices, such deep circuits decohere and accumulate gate noise long before the state can be evaluated. Angle encoding requires shallow $\mathcal{O}(n)$ gate depth, executes in microseconds, and maps naturally to non-linear kernel transformations.

#### Why are two-qubit $ZZ$ entangling gates mathematically necessary?
Without entangling gates, the quantum state is a separable product state $|\psi(x)\rangle = \bigotimes |\psi_j(x_j)\rangle$. The inner product between two product states is simply the product of individual 2D projections: $\langle \psi(x) | \psi(x') \rangle = \prod \cos(\Delta\theta_j / 2)$. A classical computer can compute this in linear $\mathcal{O}(n)$ time, offering zero quantum advantage. The $ZZ$ entangling gates generate genuine quantum entanglement, expanding the data into a $2^n$-dimensional non-linear Hilbert space that is classically hard to simulate.

---

### Module B: Execution Time & Profiling (How We Measured Runtimes)

#### How did we measure execution times in the code?
Execution times were measured directly in Cell 10 and Cell 15 using Python's high-resolution `time.time()` wrappers. For QSVM, we recorded `t0 = time.time()` before computing Nyström landmark states, running eigendecomposition, and projecting training samples, then evaluated `t_kernel = time.time() - t0`. For VQC, we timed the full 100 Adam optimization epochs including mini-batch slicing, forward expectation calculations, and gradient updates.

#### How did we get 6Q QSVM taking only ~1.9s to 3.8s per fold?
Because our QSVM employs the Nyström randomized landmark approximation with $m = 100$ balanced landmarks (50 fraud + 50 legit). Rather than evaluating the full $500 \times 500 = 250,000$ quantum transition fidelities (which would take over 15 minutes), Nyström only computes: (1) the $100 \times 100$ landmark Gram matrix (5,000 unique circuit overlaps), and (2) the $500 \times 100$ evaluation projections (50,000 overlaps). These state-vector inner products are evaluated in milliseconds. Once projected into 100D landmark space, Scikit-Learn's convex C-SVC quadratic programming solver converges in 0.05 seconds. Total time per fold: ~1.9s (Vehicle) and ~3.8s (Credit Card).

#### Why does VQC take ~280s to 450s per fold (minutes instead of seconds)?
The VQC is an iterative variational algorithm that cannot be solved via convex quadratic programming. It trains across 100 Adam gradient epochs. In every epoch, it processes a mini-batch of 50 samples (25 fraud + 25 legit). For each sample, it computes the forward expectation value $\langle Z_0 \rangle$ and calculates parameter-shift gradients across all circuit angles ($6\text{ qubits} \times 2\text{ layers} = 12\text{ parameters} \times 2\text{ shifts} = 24\text{ circuits per sample}$). This requires $24 \times 50 = 1,200$ circuit evaluations per epoch $\times 100\text{ epochs} = 120,000$ parameterized circuit executions per fold! This iterative gradient evaluation accounts for >98% of the total fold runtime.

#### Why is PennyLane 35% to 50% faster than Qiskit for the VQC loop?
PennyLane's `default.qubit` backend evaluates state-vector inner products directly via vectorised C++/NumPy routines and computes parameter-shift gradients analytically on the state vector without recompilation. Qiskit's Primitive V2 (`StatevectorEstimator`) decomposes observables into Pauli strings, executes transpilation passes, and incurs framework serialization overhead on small, highly iterative mini-batch loops (100 epochs $\times$ 50 samples).

---

### Module C: Architecture & Dynamic Qubit Selection

#### How does dynamic qubit selection work programmatically in code?
In Cell 10 of both notebooks, an automated benchmarking loop evaluates 4Q, 6Q, and 8Q configurations under identical 5-fold validation splits. The code computes Validation PR-AUC for each candidate width. It then identifies the peak width (`best_n_qubits = 6` for Credit Card, `best_n_qubits = 4` for Vehicle PL) and dynamically executes: `N_QUBITS = best_n_qubits`, re-slices the angle matrices `X_train_angles = X_train_angles[:, :N_QUBITS]`, and automatically instantiates quantum circuits with `wires=N_QUBITS` in Cells 11, 12, and 15. All downstream loss curves, plots, and models adapt dynamically.

#### Why did Credit Card select 6 Qubits?
The ULB dataset consists of 28 anonymized PCA components. Mutual Information analysis revealed that the top 6 features ($V_{14}, V_{12}, V_4, V_{10}, V_{17}, V_{11}$) form a highly cohesive fraud subspace. Expanding from 4Q to 6Q increased Validation PR-AUC from 0.8732 to 0.9117 (+3.8% gain) and ROC-AUC to 0.9772, providing the optimal discriminative resolution.

#### Why did Vehicle Insurance select 4 Qubits in PennyLane?
In Vehicle Insurance (10,794 claims), the top 4 Mutual Information features (`PolicyType`, `VehicleCategory`, `BasePolicy`, `Fault`) contain over 68% of the discriminative signal. In PennyLane, evaluating 4Q yielded a clean, noise-free Gram matrix with peak Validation PR-AUC of 0.5012 (Test F1 = 0.5677). Adding the 5th and 6th features (`MonthClaimed`, `NumberOfCars`) introduced categorical feature noise, causing 6Q PR-AUC to drop to 0.4227. Our automated protocol recognized this and locked 4Q as the winning architecture.

#### Why did 8 Qubits degrade performance on BOTH datasets?
Scaling to 8 qubits triggered two well-known quantum failure modes:
1. **Quantum Kernel Concentration:** Hilbert space dimension grows exponentially as $2^8 = 256$. For distributed tabular data, inner products between quantum states concentrate tightly around zero ($|\langle \phi(x) | \phi(x') \rangle|^2 \rightarrow 1/2^n$). The Gram matrix approaches the identity matrix, destroying the SVM's margin-separation capability.
2. **Barren Plateaus in VQCs:** In parameterized circuits, McClean et al. proved that gradient variance vanishes exponentially as $\mathcal{O}(2^{-n})$. At 8 qubits, gradient updates shrink toward zero, stalling the Adam optimizer in barren plateaus.

---

### Module D: The Nyström Landmark Approximation Mechanics

#### What is the Nyström method and why was it necessary?
Full quantum kernel SVMs require computing an $N \times N$ Gram matrix where $K_{ij} = |\langle \phi(x_i) | \phi(x_j) \rangle|^2$. For $N=500$, that requires 250,000 quantum circuit executions. The Nyström method selects a small landmark subset of $m \ll N$ samples ($m=100$). It computes the $m \times m$ landmark Gram matrix $K_{LL}$ and its eigendecomposition: $K_{LL} = U \Lambda U^T$. It then evaluates the rectangular $N \times m$ matrix $K_{XL}$ between data points and landmarks. The low-rank feature map projection is computed as: $\Phi(X) = K_{XL} \times U \times \Lambda^{-1/2}$. This projects samples into an $m$-dimensional Euclidean space where standard linear/RBF SVM solvers reproduce the quantum kernel geometry.

#### Why select 100 balanced landmarks (50 fraud + 50 legitimate)?
If landmarks were selected purely at random from the training data, only 0.17% of landmarks would be fraudulent (less than 1 fraud landmark in 100). The landmark basis would completely lack minority fraud representations, collapsing the quantum projection to pure legitimate space. By enforcing a balanced 50 fraud + 50 legitimate landmark set, the Nyström projection spans both legitimate and anomalous Hilbert sub-spaces equally.

---

### Module E: VQC Mechanics & Training Dynamics

#### How does the VQC convert quantum measurements to probabilities?
The circuit evaluates the Pauli-Z expectation value on the first readout wire: $\langle Z_0 \rangle = \langle \psi(\theta) | Z_0 | \psi(\theta) \rangle \in [-1, +1]$. This is mapped to a probability via: $p = \frac{1.0 - \langle Z_0 \rangle}{2.0}$. When $\langle Z_0 \rangle = +1$ (state $|0\rangle$, legitimate), $p = 0.0$. When $\langle Z_0 \rangle = -1$ (state $|1\rangle$, fraudulent), $p = 1.0$. This guarantees valid probability outputs in $[0, 1]$.

#### Why did VQC achieve lower F1 on Credit Card compared to QSVM?
Under extreme class imbalance (1:578 fraud ratio), the cross-entropy loss landscape becomes severely asymmetric. Even with balanced mini-batches, the parameterized rotation angles struggle to carve non-linear decision boundaries around isolated anomaly clusters on the Bloch sphere without getting stuck in local minima. QSVM, by contrast, solves a globally convex dual quadratic problem, guaranteeing the optimal maximal-margin hyperplane.

#### How do balanced mini-batches (25 fraud + 25 legit) help VQC training?
Standard random mini-batching would produce batches containing 50 legitimate transactions and 0 frauds, yielding zero gradient signal for fraud detection. Enforcing balanced 25+25 mini-batches ensures that every gradient update receives equal corrective force from both classes throughout all 100 Adam epochs.

---

### Module F: Adaptive Fusion & Safety Gating

#### Why not use a simple 50/50 average for ensemble fusion?
A naive 50/50 average assumes both models have equal calibration. On Credit Card, VQC probabilities cluster near 0.49. Forcing a 50/50 average would allow uncalibrated VQC outputs to drag down the high-precision QSVM, degrading the F1 score by more than 30%. Our calibrated fusion selects $w \approx 0.98$ on Credit Card, protecting the ensemble while utilizing VQC for trust scoring.

#### How is the fusion parameter $w$ calibrated on validation data?
The pipeline evaluates validation predictions across a fine grid $w \in [0.0, 1.0]$ in steps of 0.01. For each candidate $w$, it computes fused validation probabilities $p_v = w \cdot p_{\text{qsvm}} + (1-w) \cdot p_{\text{vqc}}$ and evaluates Validation PR-AUC. The weight achieving maximum Validation PR-AUC is frozen and applied to test data.

#### How does the Adaptive Safety Gate work, and why did it trigger on Claim #218?
The safety gate monitors inter-model divergence. If $|p_{\text{qsvm}} - p_{\text{vqc}}| > 0.40$ or JSD divergence indicates acute disagreement, the gate triggers an emergency override to $w = 1.0$ (pure QSVM). In Vehicle Insurance Claim #218 (a true legitimate claim), VQC was uncertain and predicted 60.08% fraud (false alarm). QSVM correctly evaluated it at 5.83%. The safety gate detected the 54.25% discrepancy, overrode VQC, and cleared the claim as Legitimate (Risk: 21.82/100).

---

### Module G: Governance, Hardware & Data Integrity

#### Why state-vector simulators instead of real IBM Quantum QPUs?
1. **Algorithmic Baseline Isolation:** To evaluate quantum feature maps without confounding gate errors, readout errors, and thermal relaxation ($T_1, T_2$).
2. **Sample Volume & Statistical Rigor:** 5 stochastic seeds $\times$ 500 samples $\times$ 100 Adam epochs requires >300,000 circuit executions, far exceeding public IBM QPU queue limits.
3. **Simulated Phase-Noise Stress Test:** We simulated physical noise via $\theta \rightarrow \theta + \mathcal{N}(0, (\epsilon\pi)^2)$ up to $\epsilon=0.15\pi$ in Cell 25, proving >95% AUC stability.

#### How was data leakage strictly prevented across the entire pipeline?
Through 4 airtight programmatic safeguards:
1. All categorical encoders, label encodings, and Mutual Information selectors were fitted strictly on the 70% train split.
2. `MinMaxScaler` bounds mapping features to $[0, \pi]$ were computed strictly on $X_{\text{train}}$.
3. Operational classification thresholds were swept on validation data only and frozen.
4. Ensemble fusion weights $w$ were calibrated exclusively on validation predictions.

---

# Part 3: Streamlined Slide-by-Slide Speaking Script (Slides 16–20)

---

### SLIDE 16: Implementation: Dual-Framework Quantum Pipeline & Architecture

#### [ADNAN (PennyLane Lead)] — Visual Cue: Left Box (Experimental Setup & Protocol)
> "Good morning, respected committee members and guides. On Slide 16, we present our complete end-to-end experimental protocol and dual-framework quantum pipeline.
> 
> To ensure our findings reflect genuine quantum algorithmic properties rather than software artifacts, we engineered a completely symmetric pipeline implemented across two independent quantum backends: **PennyLane** (which I spearheaded) and **Qiskit** (spearheaded by Kashish).
> 
> Looking at the **Experimental Setup on the left**:
> 1. **Zero Data Leakage:** We enforce an airtight three-way split: 70% Training, 15% Validation, and 15% Out-of-Sample Test. All feature scalers, Mutual Information selectors, and min-max bounds mapping continuous values to the angle domain $[0, \pi]$ were fitted strictly on the training partition.
> 2. **Stochastic Rigor:** Rather than reporting a single lucky split, all results are averaged across **5 independent stochastic seeds** (42, 101, 2024, 77, and 999), with full standard deviations reported.
> 3. **Validation-Only Calibration:** Thresholds and ensemble weights are optimized strictly on the validation set, and frozen before evaluating a single test sample."

#### [KASHISH (Qiskit Lead)] — Visual Cue: Right Box (QSVM, VQC & Trust Architecture)
> "Continuing on the **QSVM, VQC, and Trust Architecture on the right**:
> 
> Our pipeline evaluates two distinct quantum paradigms:
> 1. **The QSVM Branch:** Implements a 2-repetition $ZZ$-Feature Map encoding data into Hilbert space. In Qiskit, we compute quantum transition fidelities using statevector primitives, accelerated via **Nyström randomized landmark sub-sampling** with 100 balanced landmarks (50 fraud and 50 legitimate). This maps the dual optimization into a convex C-SVC solver, ensuring globally optimal convergence in under 4 seconds.
> 2. **The VQC Branch:** A parameterized circuit utilizing trainable $R_y$ rotation layers interleaved with circular CNOT entanglement ladders. We optimize the expectation value $\langle Z_0 \rangle$ across 100 Adam gradient epochs using balanced mini-batches.
> 3. **Calibrated Adaptive Fusion:** Instead of naive averaging, we calibrate a convex combination parameter $w \in [0, 1]$ on validation PR-AUC, producing $p_{\text{fused}} = w \cdot p_{\text{qsvm}} + (1-w) \cdot p_{\text{vqc}}$.
> 4. **Multi-Dimensional Trust Intelligence:** We quantify model confidence using entropy, evaluate inter-model agreement via Jensen-Shannon Divergence, and compute local KernelSHAP explanations to assign a 0–100 Risk Score for regulatory governance."

---

### SLIDE 17: Testing Results: Credit Card Fraud Detection (Performance & Qubit Optimization)

#### [ADNAN (PennyLane Lead)] — Visual Cue: Top Benchmark Table & Exact Framework Parity
> "Moving to Slide 17, we showcase the empirical results for our first dataset: the Credit Card Fraud benchmark (ULB dataset, 284,807 transactions).
> 
> Looking first at the **Benchmark Table at the top**:
> * **Exact Framework Parity on QSVM:** Notice the exact mathematical parity on the 6-Qubit QSVM branch: PennyLane and Qiskit achieved **identical performance**: **PR-AUC of 0.8794 ± 0.0251**, **ROC-AUC of 0.9647 ± 0.0059**, and **F1-Score of 0.8181 ± 0.0396**, reaching 96.20% test accuracy. This mathematical convergence proves that quantum kernel encoding functions identically across both software engines.
> * **VQC Training Dynamics:** Under extreme class skew (where fraud is only 0.17%), the VQC branch achieves an ROC-AUC of 0.778, but exhibits flat gradients in precision-recall space.
> * **Adaptive Fusion Protection:** However, because our validation gating dynamically calibrated the fusion weight $w_{\text{qsvm}} \approx 0.98$, the fused ensemble achieves a **PR-AUC of 0.8798** and **F1 of 0.8198**, completely shielding the system from VQC degradation."

#### [ADNAN (PennyLane Lead)] — Visual Cue: Bottom Graph: Multi-Qubit Optimization (4Q vs 6Q vs 8Q)
> "Now, direct your attention to the **Bottom Graph**, which illustrates our **Pre-Declared Multi-Qubit Architectural Selection**:
> * We evaluated 4Q, 6Q, and 8Q configurations on validation PR-AUC. As seen on the left bar chart and the ROC curves on the right, **6-Qubit is the undeniable sweet spot**:
>   * 4Q achieves Test PR-AUC of 0.8732 and ROC-AUC of 0.9712.
>   * **6Q peaks at Test PR-AUC of 0.9117 (+3.8% gain) and ROC-AUC of 0.9772.**
>   * Scaling up to 8Q causes performance to drop to 0.9005 PR-AUC and 0.9513 ROC-AUC. This occurs because the exponential expansion of Hilbert space ($2^8 = 256$ dimensions) causes quantum kernel values to concentrate, leading to loss of discriminative resolution. Therefore, our pipeline dynamically locked 6Q as the optimal architecture."

---

### SLIDE 18: Model Verification: Credit Card Live Inference & Framework Comparison

#### [ADNAN (PennyLane Lead)] — Visual Cue: Top Comparison Chart & Bottom-Left PennyLane Inference
> "On Slide 18, we verify our models through live transaction-level inference.
> 
> On the **top-left**, you see the 5-run performance comparison graph: QSVM and the Fused Ensemble demonstrate overlapping superior precision-recall fidelity, while VQC acts as a second-opinion consensus layer.
> 
> On the **bottom-left**, we fed an actual out-of-sample anomalous transaction (Sample #541, a true fraudulent transaction with high negative deviations in $V_{14} = -4.28$ and $V_{12} = -2.77$) into **PennyLane**:
> * PennyLane's 6Q QSVM predicts an **80.36% probability of fraud**.
> * The VQC predicts 49.32%.
> * With calibrated validation fusion ($w = 0.98$), the ensemble predicts **79.74% fraud probability**, cleanly exceeding the frozen 0.3200 cutoff to correctly classify the transaction as **FRAUD**.
> * The Multi-Dimensional Trust Engine computes a Trust Score of **54.06%** and assigns a **Risk Score of 64.39 / 100 (High Risk)**, automatically routing the transaction for immediate Human-in-the-Loop Manual Review."

#### [KASHISH (Qiskit Lead)] — Visual Cue: Bottom-Right Qiskit Inference & Cross-Framework Verification
> "Looking at the **bottom-right**, we ran this exact same test vector through **Qiskit**:
> * Qiskit's 6Q QSVM yielded **80.36%**—an exact mathematical match to PennyLane.
> * Qiskit's VQC yielded **48.57%**, producing a Fused Probability of **79.40%** ($w = 0.97$).
> * Qiskit independently flags the transaction as **FRAUD [CORRECT]**, with an identical Risk Score of **64.30 / 100** and the same policy recommendation: **Manual Review**.
> 
> This proves 100% cross-framework consensus. Regardless of whether an enterprise deploys PennyLane or Qiskit, our quantum pipeline delivers deterministic, explainable fraud detection."

---

### SLIDE 19: Testing Results: Vehicle Insurance Fraud Detection (Performance & Qubit Scaling)

#### [KASHISH (Qiskit Lead)] — Visual Cue: Top Benchmark Table: Ensemble Superiority & Runtimes
> "Turning to Slide 19, we present our second benchmark: Vehicle Insurance Claim Fraud Detection, featuring mixed categorical and numerical attributes.
> 
> In the **Benchmark Table at the top**:
> * Unlike credit card transactions, insurance claims involve subtle multi-attribute fraud patterns. Here, the **Fused Ensemble achieves definitive superiority over both individual branches**:
>   * In Qiskit, the Fused model achieves an **F1-Score of 0.5480 ± 0.0110** and an **MCC of 0.3384 ± 0.0174**, substantially outperforming single-model QSVM (F1 0.4341, MCC 0.2698).
>   * PennyLane mirrors this trend, with Fusion reaching **F1 of 0.5310** and **MCC of 0.3136**.
> * Training speed remains exceptionally fast for QSVM at **1.9 seconds per fold**, while 100-epoch VQC training averaged 283.5s in PennyLane and 369.9s in Qiskit."

#### [ADNAN (PennyLane Lead)] — Visual Cue: Bottom Graph: Dynamic Qubit Selection & Barren Plateau Avoidance
> "Directing your attention to the **Bottom Graph**, which shows our multi-qubit evaluation across 4Q, 6Q, and 8Q:
> * Notice the sharp degradation at 8Q: Validation PR-AUC drops from 0.5012 down to 0.3884, and ROC-AUC drops below 0.68. This confirms that adding secondary features introduces noise into the quantum state, triggering barren plateau onset.
> * **Dynamic Architecture Decision:** In PennyLane, our validation selection rule identified **4Q as the highest-precision winner** (Validation PR-AUC = **0.5012**, Test F1 = **0.5677**). In Qiskit, the multi-feature interaction favored 6Q (Val PR-AUC = **0.4429**).
> * Crucially, our pipeline is fully dynamic: the codebase detects the validation winner and automatically freezes the winning circuit width (instantiating 4 wires or 6 wires), ensuring that production training never over-parameterizes the quantum circuit."

---

### SLIDE 20: Model Verification: Vehicle Insurance Live Inference & Framework Comparison

#### [ADNAN (PennyLane Lead)] — Visual Cue: Bottom-Left PennyLane Adaptive Safety Gate in Action
> "On Slide 20, we demonstrate our pipeline's most important enterprise capability: **The Adaptive Safety Gate**.
> 
> In insurance fraud, falsely accusing a legitimate customer creates severe regulatory and reputational damage. On the **bottom-left**, we evaluated **Claim #218**, an actual legitimate claim.
> * The classical VQC was uncertain and over-predicted a fraud probability of **60.08%**.
> * However, the 6Q QSVM correctly evaluated the claim at only **5.83%**.
> * Because the two models diverged, the **Adaptive Safety Gate detected the discordance and automatically triggered an emergency fallback to QSVM ($w = 1.0$)**, overriding the VQC.
> * The fused probability dropped to **5.83%**, correctly clearing the claim as **LEGITIMATE [CORRECT]**, with a Low Risk Score of **21.82 / 100**, and recommending **Automated Claim Approval / Monitor**."

#### [KASHISH (Qiskit Lead)] — Visual Cue: Bottom-Right Qiskit Consensus & Policy Conclusion
> "Looking at **Qiskit on the bottom-right**:
> * Qiskit's QSVM predicted **8.24%**, while its VQC predicted 55.34%.
> * Exactly like PennyLane, Qiskit's safety gate detected the divergence, executed fallback to QSVM, and outputted **LEGITIMATE**.
> * The claim was assigned to **Tier 1 - Low Risk (18.81 / 100)** with **Automated Approval**.
> 
> In summary, our dual-framework architecture not only achieves high mathematical parity and ensemble gains, but its multi-dimensional trust engine guarantees enterprise safety by suppressing false positives and explaining every prediction through KernelSHAP."

---

# Part 4: Top 15 Teacher & Examiner Q&A Technical Defense

---

### Question 1: Why did you use state-vector simulators instead of real IBM Quantum hardware (QPUs)?
**Examiner Defense Script:**
> "We intentionally benchmarked on state-vector simulators (PennyLane `default.qubit` and Qiskit `StatevectorEstimator`) for three reasons:
> 1. **Algorithmic Baseline Isolation:** Our research evaluates the mathematical expressive power of quantum feature maps. Running on noisy NISQ QPUs would conflate algorithmic limitations with device decoherence and gate errors.
> 2. **Sample Volume & Statistical Rigor:** 5 stochastic seeds $\times$ 500 samples $\times$ 100 Adam epochs requires >300,000 circuit executions, far exceeding public IBM QPU queue limits.
> 3. **Simulated Phase-Noise Stress Test:** We simulated physical noise via $\theta \rightarrow \theta + \mathcal{N}(0, (\epsilon\pi)^2)$ up to $\epsilon=0.15\pi$ in Cell 25, demonstrating >95% AUC stability under simulated physical infidelity."

---

### Question 2: How did you measure execution times? Why is QSVM running in 2 to 4 seconds while VQC takes 5 to 7 minutes?
**Examiner Defense Script:**
> "Execution times were measured directly in Cell 10 and Cell 15 using high-resolution `time.time()` timers:
> 1. **QSVM is accelerated via the Nyström approximation with $m=100$ landmarks.** It evaluates only 5,000 overlaps for the landmark Gram matrix and 50,000 for the evaluation projection. Scikit-Learn's convex C-SVC QP solver then converges in 0.05s. Total time: ~1.9s (Vehicle) to ~3.8s (Credit Card).
> 2. **VQC is iterative and non-convex.** It executes 100 Adam epochs $\times$ 50 mini-batch samples = 5,000 forward circuit passes, plus parameter-shift gradients across 12 angles ($24\text{ circuits per sample} \times 50 \times 100 = 120,000\text{ circuit executions}$). This iterative parameter-shift loop takes ~280s to 450s per fold."

---

### Question 3: Why did PennyLane select 4Q on Vehicle Insurance while Qiskit selected 6Q?
**Examiner Defense Script:**
> "In Vehicle Insurance, the top 4 Mutual Information features (`PolicyType`, `VehicleCategory`, `BasePolicy`, `Fault`) contain over 68% of the total mutual information. In PennyLane, using only those 4 features yielded a clean kernel matrix with peak Validation PR-AUC of 0.5012 (F1=0.5677). Adding secondary features introduced categorical noise. In Qiskit, the 6Q multi-feature interaction scored 0.4429. Crucially, our pipeline uses an automated Frozen Protocol that evaluates 4Q, 6Q, 8Q on validation splits and locks the winner dynamically."

---

### Question 4: Why is PR-AUC your primary optimization metric instead of Accuracy or ROC-AUC?
**Examiner Defense Script:**
> "Accuracy is completely blind under 0.17% fraud skew: a dummy model predicting 100% legitimate achieves 99.83% accuracy while catching zero fraud. ROC-AUC is overly optimistic because the False Positive Rate denominator is dominated by 284,000 True Negatives. PR-AUC evaluates Precision against Recall, focusing strictly on the minority fraud class without distortion from true negatives."

---

### Question 5: Why did the VQC achieve such low F1 scores compared to the QSVM on Credit Card?
**Examiner Defense Script:**
> "1. **Loss Landscape Convexity:** QSVM dual optimization is convex; Nyström C-SVC guarantees the global optimum.
> 2. **Gradient Vanishing under Extreme Skew:** Under 1:578 fraud skew, cross-entropy gradients flatten on the Bloch sphere, trapping VQC in local minima.
> 3. **Adaptive Ensemble Gating:** Rather than discarding VQC, our ensemble assigns $w_{\text{qsvm}} \approx 0.98$, shielding predictions while using VQC output variance as an uncertainty metric in our Trust Engine."

---

### Question 6: What is the Nyström approximation, and why was it necessary for your QSVM?
**Examiner Defense Script:**
> "Full Gram matrix computation for $N=500$ requires $\mathcal{O}(N^2) = 250,000$ quantum circuit executions (>15 minutes). Nyström selects $m=100$ balanced landmarks (50 fraud + 50 legit), computes the $m \times m$ landmark matrix $K_{LL}$, performs eigendecomposition $K_{LL} = U \Lambda U^T$, and projects samples via $\Phi(X) = K_{XL} U \Lambda^{-1/2}$. This slashes computation from $\mathcal{O}(N^2)$ to $\mathcal{O}(m \times N)$, running in under 4 seconds with negligible approximation error."

---

### Question 7: Why is PennyLane 35% to 50% faster than Qiskit for the VQC training loop?
**Examiner Defense Script:**
> "PennyLane `default.qubit` evaluates state-vector inner products natively in C++/NumPy and computes gradients via exact analytic adjoint differentiation on state vectors. Qiskit Primitive V2 (`StatevectorEstimator`) decomposes observables into Pauli strings and runs transpilation validation overhead on each of the 100 mini-batch iterations."

---

### Question 8: How did you prevent data leakage across train, validation, and test splits?
**Examiner Defense Script:**
> "Through 4 programmatic barriers: (1) All categorical encoders and Mutual Information selectors were fitted strictly on the 70% train split. (2) `MinMaxScaler` bounds mapping features to $[0, \pi]$ were computed strictly on $X_{\text{train}}$. (3) Operational classification thresholds were swept on validation data only and frozen. (4) Ensemble fusion weights $w$ were calibrated exclusively on validation predictions."

---

### Question 9: Why didn't you just take a simple 50/50 average for the ensemble?
**Examiner Defense Script:**
> "A naive 50/50 average assumes both models have equal calibration. On Credit Card, VQC probabilities cluster near 0.49. Forcing a 50/50 average would allow uncalibrated VQC outputs to drag down the high-precision QSVM, degrading the F1 score by more than 30%. Our calibrated fusion selects $w \approx 0.98$ on Credit Card, protecting the ensemble while utilizing VQC for trust scoring."

---

### Question 10: What is the physical meaning of the Trust Score, and why is it needed?
**Examiner Defense Script:**
> "Under EU AI Act Article 13, automated high-risk financial decisions require auditability. Our Trust Score (0-100%) integrates: (1) Model Agreement via JSD (25%), (2) Shannon Entropy Confidence (25%), (3) KernelSHAP Consistency (20%), (4) Hilbert Space Behavioral Distance (15%), and (5) Nyström Geometric Distance (15%). It enables automated 3-tier routing: Auto-Approval (<35), Manual Review (35-65), and Critical Freeze (>65)."

---

### Question 11: What happens when you scale to 8 or 10 qubits? Why does performance degrade?
**Examiner Defense Script:**
> "Due to two fundamental quantum effects: (1) **Kernel Concentration:** Hilbert space dimension grows exponentially as $2^n$. For tabular data, inner products concentrate around zero ($|\langle \phi(x) | \phi(x') \rangle|^2 \rightarrow 1/2^n$), turning the Gram matrix into the identity matrix and destroying SVM margin separation. (2) **Barren Plateaus:** In parameterized VQCs, gradient variance vanishes exponentially as $\mathcal{O}(2^{-n})$, causing optimization to stall. 4 to 6 qubits is empirically optimal for tabular fraud."

---

### Question 12: Why normalize features to $[0, \pi]$ instead of $[0, 2\pi]$ or standard Z-scores?
**Examiner Defense Script:**
> "Quantum rotation operators $R_z(\theta)$ and $R_y(\theta)$ are $2\pi$-periodic. Normalizing to $[0, 2\pi]$ causes $0$ and $2\pi$ to map to the identical quantum state $|0\rangle$, creating state aliasing. Restricting to $[0, \pi]$ guarantees an injective (one-to-one) mapping across the hemisphere, where minimum values map to $|0\rangle$ and maximum values map to $|1\rangle$ without ambiguity."

---

### Question 13: How does the Adaptive Safety Gate operate during live inference?
**Examiner Defense Script:**
> "The safety gate monitors inter-model divergence. If $|p_{\text{qsvm}} - p_{\text{vqc}}| > 0.40$ or JSD agreement drops below 0.50, the gate triggers an emergency override to $w = 1.0$ (pure QSVM). In Vehicle Claim #218 (a legitimate claim), VQC was uncertain and predicted 60.08% fraud (false alarm). QSVM evaluated it at 5.83%. The gate overrode VQC, clearing the claim as Legitimate (Risk: 21.82/100)."

---

### Question 14: Why is MCC considered superior to F1-Score in statistical literature?
**Examiner Defense Script:**
> "F1-Score only considers TP, FP, and FN, completely ignoring True Negatives (TN). In imbalanced domains, a model can have a high F1 score while misclassifying negative samples. Matthews Correlation Coefficient (MCC) incorporates all four confusion matrix quadrants and produces a high score only if predictions correlate across both fraud and legitimate transactions."

---

### Question 15: How does your pipeline ensure reproducible results across different machines?
**Examiner Defense Script:**
> "We fix 5 pre-declared stochastic seeds (42, 101, 2024, 77, 999) using NumPy's modern Generator API (`np.random.default_rng(seed)`). All train/val/test splits, landmark selections, and weight initializations derive strictly from these seeds. Both PennyLane and Qiskit run identical seeds and report full means and standard deviations."

---

# Part 5: Quick-Reference Benchmark Cheatsheet & Presentation Tables

| Benchmark Dimension | Credit Card Fraud (ULB Dataset) | Vehicle Insurance Fraud Dataset |
| :--- | :--- | :--- |
| **Winning Architecture** | **6 Qubits (6Q)** | **4 Qubits (PennyLane) / 6 Qubits (Qiskit)** |
| **Top Mutual Info Features** | $V_{14}, V_{12}, V_4, V_{10}, V_{17}, V_{11}$ | PolicyType, VehicleCategory, BasePolicy, Fault |
| **QSVM Kernel Time / Fold** | $\sim 3.8\text{s} - 4.1\text{s}$ (Nyström Landmark) | $\sim 1.9\text{s}$ (Nyström Landmark) |
| **VQC Time (100 Epochs)** | PennyLane: 292s \| Qiskit: 451s | PennyLane: 283.5s \| Qiskit: 369.9s |
| **Best PR-AUC** | **0.8798** (Fused) / 0.8794 (QSVM) | **0.4665** (Fused Qiskit) / 0.4587 (QSVM) |
| **Best ROC-AUC** | **0.9647 ± 0.0059** (Exact PL/Qk Parity) | **0.7838 ± 0.0152** (Fused Ensemble) |
| **Best F1-Score** | **0.8198** (Fused PL) / 0.8181 (QSVM) | **0.5480** (Fused Qk) / **0.5310** (Fused PL) |
| **Best MCC** | **0.8038 ± 0.0410** | **0.3384** (Fused Qk) / **0.3136** (Fused PL) |
| **Adaptive Fusion Weight** | $w_{\text{qsvm}} \approx 0.98$ (Protective Gate) | $w_{\text{qsvm}} \approx 0.65 - 1.00$ (Complementary & Fallback) |
| **Live Verification Case** | Sample #541: **FRAUD [CORRECT]**<br>Risk: 64.39 / 100 $\rightarrow$ Manual Review | Claim #218: **LEGITIMATE [CORRECT]**<br>Risk: 21.82 / 100 $\rightarrow$ Auto-Approval |
