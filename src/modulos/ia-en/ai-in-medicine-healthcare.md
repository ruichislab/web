# AI in Medicine, Clinical Diagnosis, and Drug Discovery

For more than a century, medicine relied exclusively on the clinician's eye to interpret X-rays, the pathologist's eye at the microscope, and chemistry labs where testing molecules took years of trial and error. Today, deep learning algorithms assist in reading diagnostic images with high sensitivity, predict the three-dimensional structure of proteins in minutes, and analyze medical records to flag acute deterioration in hospitalized patients.

> **In short:** Artificial intelligence in healthcare acts as an analytical copilot that helps detect diseases earlier and enables scientists to design targeted drugs by modeling cellular chemistry on a computer.

---

## 1. Where It Comes From and How to Understand It Easily

The use of computers in medicine began in the 1970s with expert systems such as MYCIN, developed at Stanford University. MYCIN used hundreds of hand-crafted rules to recommend antibiotics for bloodstream infections. Although it demonstrated sound logical reasoning, it was rigid and could neither learn from new cases nor process images.

The real leap arrived with deep learning. In 2017, a Stanford team led by Andre Esteva demonstrated in *Nature* that a convolutional neural network could diagnose melanomas from photographs of the skin with accuracy comparable to board-certified dermatologists. In April 2018, the U.S. FDA authorized IDx-DR, the first autonomous software system capable of detecting diabetic retinopathy from retinal fundus images without requiring a specialist in the room.

### Two Everyday Analogies

- **The copilot in the emergency room:** An on-call radiologist has to read hundreds of chest CT scans back to back. Fatigue late in a long shift increases the risk of missing a small pulmonary embolism. The algorithm does not replace the physician; it acts as a copilot that analyzes the scan in seconds, flags the suspicious region, and moves that case to the top of the worklist for priority review.
- **The biological lock and the chemical key:** Designing a medication is like crafting an exact key for a microscopic lock (a protein inside the body or a virus). Determining the three-dimensional shape of that lock through X-ray crystallography used to take years of lab work. Systems like AlphaFold solve this puzzle by predicting how the biological chain folds in space, shrinking months of physical experimentation into minutes of computation.

---

## 2. How It Works Under the Hood

Medical artificial intelligence spans two core fronts: diagnostic image analysis and computational molecular modeling.

```
[Clinical Study: CT / X-Ray / DNA]
                ↓
[Convolutional Network / ViT / Molecular Graphs]
                ↓
[Explainable Attention Maps (Grad-CAM)]
                ↓
[Output: Suspicious Region + Clinical Probability]
```

### 1. Medical Vision and Heatmaps (Grad-CAM)

In X-rays and MRI scans, convolutional neural networks (CNNs) and vision transformers (ViTs) identify patterns in tissue density and microcalcifications. To provide clinical transparency, systems use **Grad-CAM** (*Gradient-weighted Class Activation Mapping*). This method measures the gradient of the predicted diagnosis in the network's final visual layer and overlays a thermal heatmap onto the scan: warmer colors highlight the exact tissue that triggered the model's alert.

### 2. Validation Metrics: Sensitivity and Specificity

In medicine, overall accuracy is not enough. If only one in a thousand people has a brain tumor, a defective model that classifies everyone as "healthy" would be right 99.9% of the time while leaving every sick patient untreated. For this reason, validation relies on two mathematical ratios:

```text
Sensitivity = True Positives ÷ (True Positives + False Negatives)
Specificity = True Negatives ÷ (True Negatives + False Positives)
```

- **High sensitivity:** Captures the largest possible share of truly sick patients. It is crucial in preventive screening programs to minimize false negatives and avoid sending seriously ill patients home without treatment.
- **High specificity:** Correctly identifies healthy individuals. It is essential for avoiding false positives that would lead to unnecessary invasive biopsies, medication side effects, and psychological distress.

### 3. Protein Folding with AlphaFold

Proteins are chains of amino acids that fold into three-dimensional shapes responsible for their cellular function. In 2020, AlphaFold 2 (developed at DeepMind by John Jumper and Demis Hassabis, who were awarded the 2024 Nobel Prize in Chemistry) solved this biophysical challenge after fifty years of research.

Its engine combines two techniques:
1. **Multiple Sequence Alignment (MSA):** Compares evolutionarily related genetic sequences. If two amino acids mutate together over millions of years, the model infers that they are in physical contact in three-dimensional space.
2. **Evoformer and diffusion:** Converts these relationships into spatial geometric distances. AlphaFold 3 (2024) refined this approach with molecular diffusion to predict joint interactions among proteins, DNA, RNA, and small-molecule drug inhibitors.

```python
def evaluate_screening(tp: int, tn: int, fp: int, fn: int) -> dict:
    """Calculates the clinical sensitivity and specificity of a model."""
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "sensitivity": round(sensitivity * 100, 2),
        "specificity": round(specificity * 100, 2)
    }

# Example with 1,000 mammograms:
# 85 sick cases detected (TP), 15 missed (FN), 880 healthy (TN), 20 false alarms (FP)
result = evaluate_screening(tp=85, tn=880, fp=20, fn=15)
# Produces: 85.0% sensitivity and 97.78% specificity
```

---

## 3. Where It Is Used Today in Real Life

1. **Emergency triage and vascular pathology:** Clinical platforms such as Viz.ai analyze head CT scans as soon as acquisition finishes. When signs of brain hemorrhage or large-vessel occlusion appear, they alert the on-call team immediately to accelerate clot-removal surgery.
2. **Ophthalmologic screening in primary care:** Retinal fundus cameras paired with autonomous software examine diabetic patients in general clinics, diagnosing retinal damage before irreversible vision loss occurs.
3. **Accelerated drug discovery:** Companies such as Insilico Medicine and Recursion Pharmaceuticals computationally generate candidate molecules targeting pulmonary fibrosis and cancer variants, cutting the preclinical phase from five years to little more than twelve months before human trials.
4. **Digital oncology pathology:** Segmentation algorithms analyze digitized biopsies to measure tumor-cell infiltration and quantify proliferation markers (such as Ki-67), supporting personalized treatment selection.

---

## 4. What It Does Well, Where It Fails, and What Risks It Carries

Adopting clinical algorithms brings analytical speed and consistency, yet it faces severe limits when confronted with biological diversity across patients.

| Characteristic | Traditional Diagnosis | Production AI Assistance | Hybrid Model (Physician + AI) |
| :--- | :--- | :--- | :--- |
| **Triage speed** | Hours, depending on emergency volume | Milliseconds per processed image | Fast: AI classifies and the physician prioritizes |
| **Performance under fatigue** | Declines at the end of long shifts | Constant and immune to fatigue | High: the system reinforces human attention |
| **Patient context** | Broad: integrates habits and family history | None: inspects pixel matrices only | Optimal: medical judgment contextualizes the data |
| **Rare cases** | Detects uncommon conditions via clinical judgment | Error-prone if underrepresented in training | Safe: the specialist rules out false artifacts |
| **Legal liability** | Physician and medical institution | No legal standing to bear liability | Clear: the licensed clinician owns the final decision |

### Real-World Risks and Limitations

- **Dataset shift:** A model calibrated at a major central hospital with advanced scanners can lose accuracy when deployed at a regional clinic with older machines or different radiation-dose protocols.
- **Spurious correlations:** On chest images, researchers found that some algorithms identified pneumonia not from lung-tissue lesions, but by spotting metallic markers placed by technicians on portable X-rays taken inside intensive care units.
- **Training bias:** In 2019, a study by Ziad Obermeyer in *Science* revealed that a healthcare-allocation algorithm discriminated against patients from racial minorities with chronic illnesses. The flaw arose from using historical healthcare spending as a proxy for clinical severity, ignoring socioeconomic barriers to insurance access.
- **Prospective clinical validation:** Retrospective success on static databases does not guarantee lives saved. Any software classified as a medical device (SaMD) must undergo prospective clinical trials and comply with strict regulations, such as the European MDR or FDA guidelines.

---

## 5. Related Topics

- **Computer vision:** Convolutional networks and vision transformers applied to radiological imaging.
- **Diffusion models:** Generation of molecular conformations and accelerated MRI reconstruction.
- **AI ethics, privacy, and regulation:** Protection of medical records (HIPAA and GDPR) and high-risk classification under the EU AI Act (2024).
- **Multimodal AI:** Simultaneous integration of imaging studies, electrocardiograms, and unstructured clinical notes.
