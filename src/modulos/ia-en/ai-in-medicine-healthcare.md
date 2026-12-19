# AI in Medicine, Clinical Diagnosis, and Drug Discovery

Biomedical artificial intelligence operates at two distinct physical scales: **macroscopic clinical decision support** (interpreting radiology, digital pathology, waveforms, and longitudinal electronic health records under severe uncertainty) and **microscopic molecular modeling** (predicting three-dimensional biomolecular structures, binding affinities, and de novo therapeutics). Unlike consumer web applications, healthcare deployment is governed by extreme class imbalance, highly asymmetric clinical error costs, institutional distribution shifts across hospitals, and strict regulatory validation under frameworks such as FDA Software as a Medical Device (SaMD). Mastering biomedical AI requires unifying Bayesian clinical decision theory, probability calibration, and $\mathrm{SE}(3)$-invariant geometric deep learning.

> **Key Insight:** High AUROC on retrospective hospital benchmarks does not guarantee clinical utility. Under low disease prevalence, Bayes' theorem forces Positive Predictive Value to collapse unless specificity is extraordinarily high and probabilities are strictly calibrated; simultaneously, in structural biology, achieving sub-angstrom atomic accuracy requires embedding exact Euclidean rigid-body symmetries ($\mathrm{SE}(3)$) directly into the neural loss and architecture.

---

## 1. Historical Context & Formal Problem Statement

Clinical AI began in the 1970s with symbolic expert systems—most notably Edward Shortliffe's **MYCIN** (1976) at Stanford, which encoded roughly 600 production rules and heuristic "certainty factors" to recommend antimicrobial therapy for bacteremia. Although MYCIN matched infectious-disease specialists in blinded evaluations, it was never deployed clinically due to integration friction, legal liability, and the fragility of hand-authored medical ontologies.

The statistical turn arrived through computer-aided detection (CAD) in screening mammography during the 1990s and accelerated dramatically with deep convolutional networks in the mid-2010s. Landmark retrospective studies demonstrated dermatologist-level skin lesion classification (Esteva et al., 2017) and ophthalmologist-level diabetic retinopathy grading from fundus photographs (Gulshan et al., 2016). However, subsequent external validations revealed a stark **translation gap**: models trained on single-center datasets suffered steep accuracy drops across different scanner manufacturers, patient demographics, and clinical workflows. This prompted formal clinical reporting and validation standards—including **TRIPOD+AI** for diagnostic prediction models, **CONSORT-AI** for randomized clinical trials, and FDA **Predetermined Change Control Plans (PCCPs)** governing post-market model updates.

In parallel, computational structural biology underwent a historic phase transition. For fifty years, predicting a protein's 3D atomic coordinates from its 1D amino-acid sequence—the protein folding problem—resisted physics-based energy minimization. At CASP14, DeepMind's **AlphaFold2** (Jumper et al., 2021) achieved median backbone accuracy below $1.0\text{ \AA}$ RMSD by unifying multiple sequence alignment (MSA) co-evolutionary attention (*Evoformer*) with $\mathrm{SE}(3)$-equivariant 3D structure generation (*Invariant Point Attention*). **AlphaFold3** (Abramson et al., 2024) subsequently generalized this paradigm via a *Pairformer* backbone coupled with an all-atom diffusion module capable of jointly modeling proteins, nucleic acids (DNA/RNA), small-molecule ligands, ions, and post-translational modifications.

Formally, the clinical diagnostic problem seeks a calibrated risk estimator $\hat{p}(x) = \mathbb{P}_\theta(Y = 1 \mid X = x)$ and intervention threshold $p_t \in (0, 1)$ minimizing expected asymmetric clinical loss across shifting hospital populations $\mathcal{P}_{\text{hosp}}$, while the molecular structure prediction problem seeks an $\mathrm{SE}(3)$-equivariant map $f_\theta: \mathcal{S} \to \mathbb{R}^{N_{\text{atom}} \times 3}$ minimizing geometric error up to global rigid-body motion.

---

## 2. Mathematical Foundations & Formalism

### Notation Table

| Symbol | Space / Shape | Interpretation |
| :--- | :--- | :--- |
| $X, Y$ | $\mathcal{X} \times \{0, 1\}$ | Patient clinical features (imaging/EHR) and binary disease status |
| $\hat{p}(x)$ | $[0, 1]$ | Model-predicted posterior probability of disease |
| $\pi$ | $(0, 1)$ | True population disease prevalence, $\pi = \mathbb{P}(Y = 1)$ |
| $\mathrm{Se}, \mathrm{Sp}$ | $[0, 1]$ | Sensitivity ($\mathrm{TPR}$) and Specificity ($\mathrm{TNR} = 1 - \mathrm{FPR}$) |
| $\mathrm{PPV}, \mathrm{NPV}$ | $[0, 1]$ | Positive Predictive Value and Negative Predictive Value |
| $\mathrm{LR}^+$ | $\mathbb{R}_{\ge 0}$ | Positive likelihood ratio, $\mathrm{LR}^+ = \mathrm{Se} / (1 - \mathrm{Sp})$ |
| $C_{\text{FN}}, C_{\text{FP}}$ | $\mathbb{R}_{>0}$ | Clinical utility cost of a missed diagnosis vs. false alarm / unnecessary biopsy |
| $\mathrm{NB}(p_t)$ | $\mathbb{R}$ | Decision Curve Analysis Net Benefit at risk threshold $p_t$ |
| $T_i = (R_i, t_i)$ | $\mathrm{SO}(3) \times \mathbb{R}^3$ | Local rigid-body backbone frame of amino-acid residue $i$ |
| $x_j$ | $\mathbb{R}^3$ | Predicted 3D Cartesian coordinates of atom $j$ |
| $d_{\text{clamp}}, Z$ | $\mathbb{R}_{>0}$ | FAPE distance clamping constant ($10\text{ \AA}$) and length normalization constant |
| $L, N_{\text{MSA}}$ | $\mathbb{N}$ | Protein sequence length (residues) and multiple sequence alignment depth |

### Clinical Discrimination, Low-Prevalence Bayes Collapse, and Net Benefit

> **Definition:** (AUROC vs. AUPRC and Asymmetric Bayes Decision Threshold) Let $S = \hat{p}(X)$ be a continuous diagnostic score, with $S^+ \sim S \mid (Y=1)$ and $S^- \sim S \mid (Y=0)$.
> - **AUROC** equals the concordance probability $\mathrm{AUROC} = \mathbb{P}(S^+ > S^-)$, which is mathematically **invariant to disease prevalence $\pi$**.
> - **AUPRC** integrates precision over recall, $\mathrm{AUPRC} = \int_0^1 \mathrm{PPV}(r)\,dr$, and depends directly on $\pi$ (a random classifier has $\mathrm{AUROC} = 0.5$ but $\mathrm{AUPRC} = \pi$).
> - Under asymmetric clinical misclassification costs $C_{\text{FN}}$ (missed pathology) and $C_{\text{FP}}$ (unnecessary intervention), the Bayes-optimal decision rule $\hat{Y} = \mathbf{1}\{\hat{p}(x) \ge p^*\}$ minimizes expected cost $\mathbb{E}[\mathrm{Cost}] = \hat{p}\,C_{\text{FN}}(1 - \hat{Y}) + (1 - \hat{p})\,C_{\text{FP}}\hat{Y}$ at threshold:
> $$
> p^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}}.
> $$

> **Theorem:** (Bayesian Positive Predictive Value Collapse under Low Prevalence) For any binary diagnostic test with sensitivity $\mathrm{Se} \in (0, 1]$ and specificity $\mathrm{Sp} \in (0, 1)$ deployed in a screening population with disease prevalence $\pi \in (0, 1)$, the Positive Predictive Value obeys:
> $$
> \mathrm{PPV}(\pi) = \frac{\mathrm{Se} \cdot \pi}{\mathrm{Se} \cdot \pi + (1 - \mathrm{Sp})(1 - \pi)} = \frac{1}{1 + \dfrac{1 - \pi}{\pi} \cdot \dfrac{1 - \mathrm{Sp}}{\mathrm{Se}}},
> $$
> or equivalently in posterior-odds form:
> $$
> \frac{\mathrm{PPV}(\pi)}{1 - \mathrm{PPV}(\pi)} = \mathrm{LR}^+ \cdot \frac{\pi}{1 - \pi}, \qquad \mathrm{LR}^+ = \frac{\mathrm{Se}}{1 - \mathrm{Sp}}.
> $$

*Derivation and clinical implication:* Applying Bayes' rule directly to $\mathbb{P}(Y = 1 \mid \hat{Y} = 1)$ yields the numerator $\mathbb{P}(\hat{Y}=1 \mid Y=1)\mathbb{P}(Y=1) = \mathrm{Se}\,\pi$ and denominator $\mathrm{Se}\,\pi + \mathbb{P}(\hat{Y}=1 \mid Y=0)\mathbb{P}(Y=0) = \mathrm{Se}\,\pi + (1 - \mathrm{Sp})(1 - \pi)$. Dividing numerator and denominator by $\mathrm{Se}\,\pi$ gives the closed-form scaling with the prior odds ratio $(1 - \pi)/\pi$. In rare-disease screening (e.g., $\pi = 10^{-3}$), $(1 - \pi)/\pi \approx 999$: even a highly accurate test with $\mathrm{Se} = 0.95$ and $\mathrm{Sp} = 0.95$ ($\mathrm{LR}^+ = 19$) yields $\mathrm{PPV} = \frac{19}{19 + 999} \approx 1.87\%$. Over $98\%$ of alerts are false positives—inducing severe clinician alert fatigue despite a seemingly impressive AUROC above $0.98$.

To evaluate whether a model actually improves clinical actionability over "treat all" or "treat none" baselines, Vickers and Elkin (2006) introduced **Decision Curve Analysis (DCA)** via **Net Benefit** at any clinically chosen probability threshold $p_t$:

$$
\mathrm{NB}(p_t) = \frac{\mathrm{TP}(p_t)}{N} - \frac{\mathrm{FP}(p_t)}{N} \cdot \left( \frac{p_t}{1 - p_t} \right).
$$

Notice that the weighting factor $\frac{p_t}{1 - p_t} = \frac{C_{\text{FP}}}{C_{\text{FN}}}$ encodes the exact clinical exchange rate implied by choosing threshold $p_t$: if a physician requires only $p_t = 0.05$ risk to order a follow-up scan, they implicitly value avoiding $1$ missed cancer as worth up to $19$ false-positive follow-up scans. Crucially, DCA requires **calibrated probabilities**, measured via **Expected Calibration Error (ECE)** across $M$ probability bins $B_m$:

$$
\mathrm{ECE} = \sum_{m=1}^{M} \frac{|B_m|}{N} \Big| \mathrm{acc}(B_m) - \mathrm{conf}(B_m) \Big|.
$$

### $\mathrm{SE}(3)$-Invariant Geometric Deep Learning: AlphaFold FAPE and pLDDT

A protein structure in 3D space has no canonical global origin or orientation: rotating every atom by $Q \in \mathrm{SO}(3)$ and shifting by $b \in \mathbb{R}^3$ produces the physically identical molecule. However, amino acids are **chiral** (L-amino acids vs. D-amino acids): reflecting coordinates through a mirror ($Q \in \mathrm{O}(3)$ with $\det(Q) = -1$) produces a biologically invalid stereoisomer. Pure pairwise Euclidean distance matrices $\|x_i - x_j\|_2$ cannot distinguish a protein from its mirror image.

AlphaFold2 solved this by representing every residue $i \in \{1, \dots, L\}$ via a local right-handed rigid-body frame $T_i = (R_i, t_i) \in \mathrm{SE}(3)$ constructed from the backbone $\mathrm{N}$–$\mathrm{C}_\alpha$–$\mathrm{C}$ triangle using Gram-Schmidt orthogonalization, where $T_i \circ v = R_i v + t_i$ and its exact inverse is $T_i^{-1} \circ x = R_i^\top (x - t_i)$.

> **Definition:** (Frame Aligned Point Error — FAPE; Jumper et al., 2021) Given predicted residue frames $\{T_i\}_{i=1}^{N_{\text{frames}}}$, predicted atom positions $\{x_j\}_{j=1}^{N_{\text{atoms}}}$, and ground-truth counterparts $\{T_i^{\text{true}}, x_j^{\text{true}}\}$, the FAPE loss aligns every atom $j$ into every local frame $i$ before computing clamped Euclidean distance:
> $$
> d_{ij} = \sqrt{ \big\| T_i^{-1} \circ x_j - (T_i^{\text{true}})^{-1} \circ x_j^{\text{true}} \big\|_2^2 + \epsilon },
> $$
> $$
> \mathcal{L}_{\mathrm{FAPE}} = \frac{1}{Z \cdot N_{\text{frames}} N_{\text{atoms}}} \sum_{i=1}^{N_{\text{frames}}} \sum_{j=1}^{N_{\text{atoms}}} \min\big( d_{\text{clamp}},\, d_{ij} \big).
> $$

Under any global proper rigid motion $g = (Q, b) \in \mathrm{SE}(3)$, both frames and atoms transform covariantly: $T_i' = (Q R_i,\, Q t_i + b)$ and $x_j' = Q x_j + b$. Computing the transformed local coordinate yields exact cancellation:

$$
(T_i')^{-1} \circ x_j' = (Q R_i)^\top \big( (Q x_j + b) - (Q t_i + b) \big) = R_i^\top Q^\top Q (x_j - t_i) = R_i^\top (x_j - t_i) = T_i^{-1} \circ x_j,
$$

because $Q^\top Q = I_3$. Conversely, under a mirror reflection $M$ with $\det(M) = -1$, right-handed Gram-Schmidt frame reconstruction flips the cross-product basis vector relative to the reflected atoms, yielding $d_{ij} > 0$ and explicitly penalizing chirality violations! Alongside coordinates, AlphaFold predicts a calibrated per-residue structural confidence score **pLDDT** $\in [0, 100]$ estimating the Local Distance Difference Test (lDDT-$\mathrm{C}_\alpha$) against ground truth: values $>90$ indicate high atomic accuracy, $70$–$90$ indicate reliable backbone topology, and $<50$ often correlate with intrinsically disordered protein regions.

### Quantitative Complexity and Computational Scaling

- **AlphaFold2 Evoformer / Pairformer Bottleneck:** Maintaining the pairwise residue representation $z \in \mathbb{R}^{L \times L \times c_z}$ requires $O(L^2 c_z)$ memory, while **Triangle Multiplicative Updates** and **Triangle Self-Attention** enforce approximate triangle-inequality consistency across triples of residues $(i, j, k)$ at cubic time complexity $O(L^3 c_z)$. Meanwhile, MSA row-wise attention scales as $O(N_{\text{MSA}} L^2 c_m)$. Because $L^3$ grows explosively for large multi-chain complexes ($L > 2{,}000$), training relies on spatial cropping ($L_{\text{crop}} \approx 256$–$512$) and gradient checkpointing.
- **Whole-Slide Digital Pathology:** A single H&E gigapixel slide ($100{,}000 \times 100{,}000$ pixels) exceeds GPU memory by three orders of magnitude, requiring Multiple Instance Learning (MIL) architectures that tile slides into $K \approx 10^4$ tissue patches, extract frozen vision-foundation embeddings in $O(K)$, and aggregate patch attention weights in $O(K d)$.

---

## 3. Systems Architecture & Production Implementation

Production biomedical AI combines two rigorous verification components: (1) a **Clinical Screening, Temperature Calibration, and Decision Curve Auditor** ensuring probabilities are calibrated and yield positive Net Benefit under true deployment prevalence, and (2) an **exact $\mathrm{SE}(3)$-invariant FAPE loss module** for structural molecular modeling.

```python
from typing import Dict, Tuple
import numpy as np


def compute_auroc_auprc(y_true: np.ndarray, y_score: np.ndarray) -> Tuple[float, float]:
    """Exact AUROC and AUPRC via threshold sweep (no external sklearn dependency)."""
    order = np.argsort(-y_score, kind="mergesort")
    y_sorted = y_true[order]
    n_pos = float(np.sum(y_sorted == 1))
    n_neg = float(np.sum(y_sorted == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5, 0.0

    tp = np.cumsum(y_sorted == 1)
    fp = np.cumsum(y_sorted == 0)
    tpr = tp / n_pos
    fpr = fp / n_neg
    precision = tp / np.maximum(tp + fp, 1.0)

    # Prepend origin for exact trapezoidal ROC and step-wise PR integration
    auroc = float(np.trapz(np.concatenate([[0.0], tpr]), np.concatenate([[0.0], fpr])))
    recall_diff = np.diff(np.concatenate([[0.0], tpr]))
    auprc = float(np.sum(recall_diff * precision))
    return auroc, auprc


def clinical_screening_audit(
    y_true: np.ndarray,
    logits: np.ndarray,
    threshold: float = 0.05,
    temperature: float = 1.0,
    n_bins: int = 10,
) -> Dict[str, float]:
    """Evaluate AUROC, AUPRC, PPV/NPV, ECE, and Decision Curve Net Benefit."""
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits / temperature, -30.0, 30.0)))
    preds = (probs >= threshold).astype(int)
    N = float(len(y_true))

    tp = float(np.sum((y_true == 1) & (preds == 1)))
    fp = float(np.sum((y_true == 0) & (preds == 1)))
    tn = float(np.sum((y_true == 0) & (preds == 0)))
    fn = float(np.sum((y_true == 1) & (preds == 0)))

    prevalence = float(np.mean(y_true))
    sensitivity = tp / max(tp + fn, 1.0)
    specificity = tn / max(tn + fp, 1.0)
    ppv = tp / max(tp + fp, 1.0)
    npv = tn / max(tn + fn, 1.0)

    # Decision Curve Analysis Net Benefit vs. "Treat All" baseline
    odds_weight = threshold / (1.0 - threshold)
    net_benefit_model = (tp / N) - (fp / N) * odds_weight
    net_benefit_treat_all = prevalence - (1.0 - prevalence) * odds_weight

    # Expected Calibration Error (ECE)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (probs >= lo) & (probs < hi if hi < 1.0 else probs <= hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))

    auroc, auprc = compute_auroc_auprc(y_true, probs)
    return {
        "prevalence": prevalence,
        "auroc": auroc,
        "auprc": auprc,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "ppv": ppv,
        "npv": npv,
        "ece": ece,
        "net_benefit_model": net_benefit_model,
        "net_benefit_treat_all": net_benefit_treat_all,
    }


def build_backbone_frames(
    n_coords: np.ndarray,   # shape: (L, 3) Nitrogen backbone atoms
    ca_coords: np.ndarray,  # shape: (L, 3) Alpha-carbon atoms (origin t_i)
    c_coords: np.ndarray,   # shape: (L, 3) Carbonyl carbon atoms
    eps: float = 1e-8,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct right-handed local SE(3) residue frames via Gram-Schmidt (AlphaFold2 Alg. 21)."""
    v1 = c_coords - ca_coords                                   # shape: (L, 3)
    v2 = n_coords - ca_coords                                   # shape: (L, 3)
    e1 = v1 / np.maximum(np.linalg.norm(v1, axis=-1, keepdims=True), eps)
    u2 = v2 - np.sum(e1 * v2, axis=-1, keepdims=True) * e1
    e2 = u2 / np.maximum(np.linalg.norm(u2, axis=-1, keepdims=True), eps)
    e3 = np.cross(e1, e2)                                       # right-handed cross product
    # Rotation matrices R_i with columns [e1, e2, e3]: shape (L, 3, 3)
    rotations = np.stack([e1, e2, e3], axis=-1)
    return rotations, ca_coords


def compute_fape_loss(
    pred_R: np.ndarray,     # shape: (F, 3, 3) predicted frame rotations
    pred_t: np.ndarray,     # shape: (F, 3)    predicted frame translations
    pred_x: np.ndarray,     # shape: (A, 3)    predicted atom coordinates
    true_R: np.ndarray,     # shape: (F, 3, 3) ground-truth frame rotations
    true_t: np.ndarray,     # shape: (F, 3)    ground-truth frame translations
    true_x: np.ndarray,     # shape: (A, 3)    ground-truth atom coordinates
    d_clamp: float = 10.0,
    z_scale: float = 10.0,
    eps: float = 1e-4,
) -> float:
    """
    Exact SE(3)-invariant, chirality-sensitive Frame Aligned Point Error (FAPE).
    Aligns every atom j into every local residue frame i: x_ij = R_i^T (x_j - t_i).
    """
    # Broadcast differences: shape (F, A, 3)
    pred_diff = pred_x[None, :, :] - pred_t[:, None, :]
    true_diff = true_x[None, :, :] - true_t[:, None, :]

    # Local coordinates via batched R_i^T @ (x_j - t_i): shape (F, A, 3)
    pred_local = np.einsum("fki,fak->fai", pred_R, pred_diff)
    true_local = np.einsum("fki,fak->fai", true_R, true_diff)

    sq_dist = np.sum((pred_local - true_local) ** 2, axis=-1)   # shape: (F, A)
    dist = np.sqrt(sq_dist + eps)
    clamped = np.minimum(dist, d_clamp)
    return float(np.mean(clamped) / z_scale)
```

In hospital production pipelines, clinical decision models sit behind **FHIR/HL7 interoperability layers** with asynchronous shadow-mode deployment: every prediction is logged alongside clinician ground-truth outcomes for $3$–$6$ months to monitor covariate shift, recalibrate temperature $T$, and verify Net Benefit before enabling active EHR alerts.

---

## 4. Empirical Benchmarks, Trade-offs & Failure Modes

Biomedical AI systems span a broad spectrum of clinical readiness, physical grounding, and failure profiles.

| Biomedical AI Domain / System | Input Modality | Canonical Evaluation Metric | Validation Maturity | Compute / Latency Profile | Dominant Failure Regime |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Screening Radiology CNN/ViT (e.g., Mammography, Retinopathy) | 2D/3D DICOM images | AUROC, Sensitivity at fixed Specificity, Recall rate | Multiple FDA 510(k)/De Novo clearances & prospective RCTs | Milliseconds–seconds per study on single GPU | Cross-scanner domain shift & shortcut confounding |
| Longitudinal EHR Early Warning (Sepsis / Deterioration) | Irregular time-series vitals, labs, clinical notes | AUPRC, Lead-time Sensitivity, Alert-to-Event Ratio | Mixed prospective outcomes; widespread vendor drift | Real-time streaming ($<1\text{ s}$ per patient update) | Low-prevalence alert fatigue & label timing leakage |
| Clinical Multimodal LLMs (e.g., Med-PaLM 2) | Clinical notes, medical exams, imaging | MedQA accuracy, physician consensus rubric, hallucination rate | Research / ambient scribing; not autonomous diagnosis | High ($1$–$10\text{ s}$ per query, multi-GPU serving) | Sycophancy, fabricated citations, uncalibrated confidence |
| AlphaFold2 (Evoformer + IPA) | 1D amino-acid sequence + MSA | TM-score, GDT_TS, backbone RMSD, pLDDT | Wet-lab validated across $>200\text{M}$ predicted structures | Minutes per protein ($O(L^3)$); hours for large complexes | Single static conformer; limited apo-to-holo dynamics |
| AlphaFold3 (Pairformer + Diffusion) | Joint protein, DNA/RNA, small-molecule ligands | Interface LDDT, ligand RMSD $<2\text{ \AA}$, DockQ | Experimental structural benchmark (PoseBusters / CASP) | High ($O(L^3)$ trunk + iterative diffusion sampling) | Hallucinated stereochemistry / physical clashes in disordered tails |
| De Novo Generative Protein / Drug Design (RFdiffusion) | Structural motif constraints / target pockets | In silico self-consistency (scTM), wet-lab binding ($K_d$) | Preclinical wet-lab hits; early Phase I/II pipelines | High sampling + experimental synthesis bottleneck | Assay failure due to ADMET toxicity & immunogenicity |

> **Failure Mode:** **Hospital Confounding and Shortcut Learning (Zech et al., 2018).** Deep chest-radiograph classifiers trained across multi-institution cohorts frequently achieve $>0.93$ internal AUROC by exploiting hospital-specific portable X-ray watermarks, patient positioning, and ICU lead wires rather than pulmonary infiltrates. Because portable scanners are preferentially rolled to critically ill ICU patients, scanner metadata correlates strongly with pneumonia prevalence, causing catastrophic accuracy collapse when evaluated on external outpatient hospitals.

> **Failure Mode:** **Label Leakage and Outcome Timing Distortion in EHR Models.** In sepsis prediction, retrospective timestamps often include blood-culture orders or broad-spectrum antibiotic administration *before* the formal billing diagnosis timestamp. Models inadvertently learn to detect that a clinician already suspected sepsis rather than predicting clinical deterioration hours in advance—rendering retrospective AUROC artificially inflated while adding zero proactive clinical value.

> **Failure Mode:** **The ADMET Attrition Cliff in AI Drug Discovery.** Even when geometric deep learning predicts a nanomolar-affinity binder ($K_d < 10\text{ nM}$) for a protein target, over $90\%$ of drug candidates fail in human clinical trials due to Absorption, Distribution, Metabolism, Excretion, and Toxicity (ADMET), off-target promiscuity, or invalid biological target hypotheses. Structural prediction accelerates hit identification ($6$–$18$ months), yet human physiological complexity remains the dominant clinical bottleneck.

### Open Research Frontiers

1. **Conformational Ensembles and Molecular Dynamics Emulation:** Moving beyond static minimum-energy crystal structures toward Boltzmann generators and flow-matching models that sample the full thermodynamic equilibrium distribution of flexible proteins and cryptic allosteric binding pockets.
2. **Prospective Human-AI Teaming RCTs:** Shifting evaluation from standalone model-vs.-doctor comparisons to pragmatic randomized controlled trials measuring whether AI assistance measurably reduces morbidity, mortality, diagnostic delay, and clinician burnout without inducing automation bias.
3. **Virtual Cell Foundation Models:** Integrating single-cell RNA-seq, spatial transcriptomics, proteomics, and CRISPR perturbation assays to predict cellular state transitions under novel chemical or genetic interventions prior to wet-lab execution.

---

## 5. Graduate Seminar Self-Check

:::exercise Bayesian PPV Collapse and Cost-Sensitive Thresholding in Cancer Screening
An AI screening classifier for a rare malignancy with true population prevalence $\pi = 0.002$ ($2$ cases per $1{,}000$ screened patients) achieves Sensitivity $\mathrm{Se} = 0.96$ and Specificity $\mathrm{Sp} = 0.95$.
1. Compute the Positive Likelihood Ratio $\mathrm{LR}^+$ and the exact Positive Predictive Value $\mathrm{PPV}(\pi)$.
2. Keeping $\mathrm{Se} = 0.96$ fixed, what minimum Specificity $\mathrm{Sp}_{\min}$ is required to ensure at least $20\%$ of positive alerts correspond to true malignancies ($\mathrm{PPV} \ge 0.20$)?
3. Suppose missing a true cancer incurs cost $C_{\text{FN}} = 50$ utility units while an unnecessary diagnostic biopsy incurs $C_{\text{FP}} = 1$ unit. Compute the Bayes-optimal probability threshold $p^*$ and the corresponding Net Benefit weighting factor $\frac{p^*}{1 - p^*}$.
:::solution
1. First compute the Positive Likelihood Ratio:
$$
\mathrm{LR}^+ = \frac{\mathrm{Se}}{1 - \mathrm{Sp}} = \frac{0.96}{1 - 0.95} = \frac{0.96}{0.05} = 19.2.
$$
Using Bayes' rule in PPV form with $\pi = 0.002$ ($1 - \pi = 0.998$):
$$
\mathrm{PPV} = \frac{0.96 \times 0.002}{0.96 \times 0.002 + 0.05 \times 0.998} = \frac{0.00192}{0.00192 + 0.04990} = \frac{0.00192}{0.05182} \approx 0.03705 \quad (3.71\%).
$$
Thus, over $96.3\%$ of flagged patients are false positives despite $96\%$ sensitivity and $95\%$ specificity.
2. To achieve $\mathrm{PPV} \ge 0.20$, the posterior odds must satisfy $\frac{\mathrm{PPV}}{1 - \mathrm{PPV}} \ge \frac{0.20}{0.80} = 0.25$. Using $\mathrm{Odds}_{\text{post}} = \mathrm{LR}^+ \cdot \frac{\pi}{1 - \pi}$:
$$
\frac{0.96}{1 - \mathrm{Sp}_{\min}} \cdot \frac{0.002}{0.998} \ge 0.25 \implies 1 - \mathrm{Sp}_{\min} \le \frac{0.96 \times 0.002}{0.25 \times 0.998} = \frac{0.00192}{0.2495} \approx 0.007695.
$$
Hence:
$$
\mathrm{Sp}_{\min} \ge 1 - 0.007695 \approx 0.9923 \quad (99.23\%).
$$
Reducing false alarms to an operationally acceptable $4:1$ ratio demands pushing specificity from $95\%$ to over $99.23\%$—a $6.5\times$ reduction in false-positive rate.
3. For $C_{\text{FN}} = 50$ and $C_{\text{FP}} = 1$, the Bayes-optimal decision threshold is:
$$
p^* = \frac{C_{\text{FP}}}{C_{\text{FP}} + C_{\text{FN}}} = \frac{1}{1 + 50} = \frac{1}{51} \approx 0.0196 \quad (1.96\%).
$$
The corresponding Decision Curve Analysis Net Benefit weight is $\frac{p^*}{1 - p^*} = \frac{1}{50} = 0.02$, confirming that even a test with $\mathrm{PPV} = 3.71\% > p^*$ yields strictly positive Net Benefit over treating no one, provided the model's probabilities are well calibrated around $2\%$.
:::

:::exercise Proving $\mathrm{SE}(3)$ Invariance and Reflection Sensitivity of FAPE
Let a local residue frame be constructed from backbone atoms $(x_{\mathrm{N}}, x_{\mathrm{C}_\alpha}, x_{\mathrm{C}})$ via Gram-Schmidt orthogonalization: $e_1 = \widehat{x_{\mathrm{C}} - x_{\mathrm{C}_\alpha}}$, $e_2 = \widehat{(x_{\mathrm{N}} - x_{\mathrm{C}_\alpha})_\perp}$, and $e_3 = e_1 \times e_2$, forming $R = [e_1,\, e_2,\, e_3]$ and translation $t = x_{\mathrm{C}_\alpha}$.
1. Prove algebraically that applying any proper rigid motion $(Q, b) \in \mathrm{SE}(3)$ (where $Q^\top Q = I_3$ and $\det(Q) = +1$) to all atomic coordinates leaves the local coordinate vector $T^{-1} \circ x_j = R^\top (x_j - t)$ strictly invariant.
2. Show what happens to $T^{-1} \circ x_j$ under an improper reflection $M \in \mathrm{O}(3)$ with $\det(M) = -1$ (for instance, $M = \mathrm{diag}(1, 1, -1)$), proving why FAPE detects chiral mirror-image errors whereas pairwise distance matrices do not.
:::solution
1. Under a global proper transformation $x \mapsto Q x + b$ with $Q \in \mathrm{SO}(3)$:
- Relative vectors transform purely linearly: $v'_1 = (Q x_{\mathrm{C}} + b) - (Q x_{\mathrm{C}_\alpha} + b) = Q v_1$ and $v'_2 = Q v_2$.
- Because $Q$ is orthogonal, norms and inner products are preserved, so $e'_1 = Q e_1$ and $e'_2 = Q e_2$.
- For any $Q \in \mathrm{SO}(3)$ ($\det(Q) = +1$), the cross product is strictly equivariant: $e'_3 = (Q e_1) \times (Q e_2) = (\det Q)\, Q (e_1 \times e_2) = + Q e_3$.
- Therefore $R' = [Q e_1,\, Q e_2,\, Q e_3] = Q R$, and $t' = Q t + b$.
- Evaluating the transformed local coordinate of any atom $x_j$:
$$
(T')^{-1} \circ x'_j = (R')^\top (x'_j - t') = (Q R)^\top \big( Q(x_j - t) \big) = R^\top Q^\top Q (x_j - t) = R^\top (x_j - t) = T^{-1} \circ x_j.
$$
Thus every pairwise aligned error $d_{ij}$ and the entire FAPE loss are identically invariant under $\mathrm{SE}(3)$.
2. Now apply an improper reflection $M \in \mathrm{O}(3)$ with $\det(M) = -1$. Again $e'_1 = M e_1$ and $e'_2 = M e_2$, because orthogonal reflections preserve angles and lengths. However, the right-handed cross product satisfies the pseudovector identity:
$$
e'_3 = (M e_1) \times (M e_2) = (\det M)\, M (e_1 \times e_2) = - M e_3.
$$
Consequently, $R' = M R \, \mathrm{diag}(1, 1, -1)$, and the local coordinate transforms as:
$$
(T')^{-1} \circ x'_j = \mathrm{diag}(1, 1, -1)\, R^\top M^\top M (x_j - t) = \mathrm{diag}(1, 1, -1)\, (T^{-1} \circ x_j).
$$
The third local coordinate flips sign ($z_{ij} \mapsto -z_{ij}$)! Whenever an atom does not lie in the backbone $\mathrm{N}$–$\mathrm{C}_\alpha$–$\mathrm{C}$ plane ($z_{ij} \neq 0$, which holds for every side-chain $\mathrm{C}_\beta$ atom and distant fold contact), $\| (T')^{-1} \circ x'_j - (T^{\text{true}})^{-1} \circ x^{\text{true}}_j \|_2 = 2 |z_{ij}| > 0$, penalizing the wrong stereoisomer. In contrast, pairwise distances satisfy $\|M x_i - M x_j\|_2 = \|x_i - x_j\|_2$, making distance-only losses blind to chirality.
:::

:::exercise Cubic Scaling of Evoformer Triangle Attention in Protein Complexes
In AlphaFold2's Evoformer trunk, the pair representation $z \in \mathbb{R}^{L \times L \times c_z}$ has channel width $c_z = 128$ (stored in `bfloat16`, $2\text{ bytes}$ per scalar), and each of the $48$ Evoformer blocks executes Triangle Multiplicative Updates and Triangle Self-Attention with time complexity scaling as $O(L^3 c_z)$ and pair-activation memory scaling as $O(L^2 c_z)$.
1. Compute the memory footprint (in megabytes) of a single pair tensor $z$ at training crop length $L_1 = 384$ versus a large multi-chain antibody-antigen complex of length $L_2 = 1{,}536$.
2. By what factor do total pair-tensor memory and Triangle Attention FLOPs increase when scaling from $L_1 = 384$ to $L_2 = 1{,}536$, and what architectural strategies make inference at $L_2 = 1{,}536$ feasible on a single $80\text{ GB}$ GPU?
:::solution
1. The memory of a single pair tensor $z$ in bytes is $L^2 \cdot c_z \cdot 2$:
- For $L_1 = 384$:
$$
M(L_1) = 384^2 \times 128 \times 2 = 147{,}456 \times 256 = 37{,}748{,}736 \text{ bytes} = 36.0 \text{ MiB}.
$$
- For $L_2 = 1{,}536$:
$$
M(L_2) = 1{,}536^2 \times 128 \times 2 = 2{,}359{,}296 \times 256 = 603{,}979{,}776 \text{ bytes} = 576.0 \text{ MiB}.
$$
(Note that during un-checkpointed training across $48$ blocks with multiple intermediate $L \times L$ attention score matrices of shape $(H, L, L, L)$ before reduction, peak activation memory explodes far beyond a single tensor!)
2. Since $L_2 / L_1 = 1{,}536 / 384 = 4$:
- Pair-representation memory scales quadratically: $4^2 = 16\times$.
- Triangle Self-Attention and Multiplicative Update FLOPs scale cubically: $4^3 = 64\times$.
At inference time (no backward activation graph), feasibility on an $80\text{ GB}$ GPU is achieved via **sub-batching (chunking)** along the outer residue axis of Triangle Attention (processing slices of size $B_{\text{chunk}} \ll L$ sequentially so temporary attention logits require $O(B_{\text{chunk}} L^2)$ rather than $O(L^3)$ memory), fused FlashAttention-style kernels for triangular attention, and low-precision (`bf16`/`fp8`) matmuls.
:::

---

## 6. Primary Literature & Peer-Reviewed References

1. **Shortliffe, E. H. (1976).** *Computer-Based Medical Consultations: MYCIN.* Elsevier, New York.
2. **Vickers, A. J., & Elkin, E. B. (2006).** *Decision Curve Analysis: A Novel Method for Evaluating Prediction Models.* Medical Decision Making, 26(6), 565–574.
3. **Gulshan, V., Peng, L., Coram, M., Stumpe, M. C., Wu, D., Narayanaswamy, A., et al. (2016).** *Development and Validation of a Deep Learning Algorithm for Detection of Diabetic Retinopathy in Retinal Fundus Photographs.* JAMA, 316(22), 2402–2410.
4. **Esteva, A., Kuprel, B., Novoa, R. A., Ko, J., Swetter, S. M., Blau, H. M., & Thrun, S. (2017).** *Dermatologist-Level Classification of Skin Cancer with Deep Neural Networks.* Nature, 542(7639), 115–118.
5. **Zech, J. R., Badgeley, M. A., Liu, M., Costa, A. B., Titano, J. J., & Oermann, E. K. (2018).** *Variable Generalization Performance of a Deep Learning Model to Detect Pneumonia in Chest Radiographs: A Cross-Sectional Study.* PLOS Medicine, 15(11), e1002683.
6. **Jumper, J., Evans, R., Pritzel, A., Green, T., Figurnov, M., Ronneberger, O., et al. (2021).** *Highly Accurate Protein Structure Prediction with AlphaFold.* Nature, 596(7873), 583–589.
7. **Singhal, K., Azizi, S., Tu, T., Mahdavi, S. S., Wei, J., Chung, H. W., et al. (2023).** *Large Language Models Encode Clinical Knowledge.* Nature, 620(7972), 172–180.
8. **Abramson, J., Adler, J., Dunger, J., Evans, R., Green, T., Pritzel, A., et al. (2024).** *Accurate Structure Prediction of Biomolecular Interactions with AlphaFold 3.* Nature, 630(8016), 493–500.
