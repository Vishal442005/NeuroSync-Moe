# NeuroSync-MoE Release v1.1.0

**Release Tag:** `v1.1.0`  
**Release Date:** 2026-11-05  
**DOI:** [10.5281/zenodo.1427798271](https://doi.org/10.5281/zenodo.1427798271)  
**Authors:**
- **Vishal Chandel** (Given Name: *Vishal*, Family Name: *Chandel*)
  - **ORCID:** [0009-0006-0552-8551](https://orcid.org/0009-0006-0552-8551)
  - Department of Electronics and Communication Engineering, Jawaharlal Nehru Government Engineering College (JNGEC), Sundernagar, Mandi, Himachal Pradesh 175018, India
  - Email: `chandelvishal445@gmail.com`
- **Dr. Richa Sharma**
  - Department of Instrumentation and Control Engineering, Dr. B. R. Ambedkar National Institute of Technology (NITJ), Jalandhar, Punjab 144008, India
  - Email: `richas@nitj.ac.in`

---

## 🎯 Proposed Paper & Title

> **NeuroSync-MoE: Hierarchical Spectral-Spatial Mixture of Experts with Contrastive Pre-training and Test-Time Latent Diffusion for Subject-Independent EEG Alcoholism Biomarker Discovery**

---

## 🚀 Key Highlights & What's New in v1.1.0

### 1. Author Metadata & ORCID Integration
- Formally registered and bound author identifiers across all machine-readable metadata formats:
  - `CITATION.cff` updated to version `1.1.0` with verified given/family names and ORCID `https://orcid.org/0009-0006-0552-8551`.
  - `.zenodo.json` synchronized for automatic Zenodo deposit minting upon GitHub release publication.
  - IEEE LaTeX source (`manuscript_ieee.tex` and `latex_paper/main.tex`), Word manuscript (`manuscript_bspc.docx`), and Markdown draft (`manuscript_draft.md`) updated with hyperlinked ORCID.

### 2. Scaled Publication Typography ($1.4\times$) & Zero Text Overlap
- All 24 primary and deep insight research plots refreshed with a strict $1.4\times$ font scaling standard:
  - Base font size: $10.5 \to 14.7\text{ pt}$
  - Axis titles: $16.8\text{ pt}$, Axis labels: $16.1\text{ pt}$
  - Tick labels: $14.0\text{ pt}$, Legend labels: $13.3\text{ pt}$
  - Heatmap and confusion matrix annotations: $14.0\text{ pt}$ bold
- Enlarged figure canvas dimensions ($18–25\%$) and expanded headroom to completely eliminate label collisions, bracket crossings, and text truncations.

### 3. Full-Width Single-Column LaTeX Tables (`table*`)
- All 10 tables in the IEEE LaTeX manuscript converted to `\begin{table*}[t]` environments, ensuring clean, un-cramped display across two-column journal pages.

### 4. Tri-Cohort Clinical Scale (82,900 Trials, 235 Subjects)
- Benchmarking across 3 independent human clinical cohorts:
  1. Primary SUNY Downstate UCI dataset (122 subjects, 11,057 trials, 57 channels)
  2. Secondary OpenNeuro `ds008851` (60 subjects, 20,854 trials, 8 channels)
  3. Tertiary OpenNeuro `ds005907` (53 subjects, 50,989 trials, 38 channels)
- Evaluated strictly under subject-stratified holdout conditions (leak-free), achieving 64.68% holdout accuracy (+6.49% over EEGNet) and collapsing the generalization gap to 3.58%.

### 5. Multi-Venue Submission Packages
- **IEEE TNSRE LaTeX Package:** Standalone `main.tex`, `main.pdf` (12 pages), `IEEEtran.cls`, all vector PDF figures, and `neurosync_moe_latex_paper.zip` for Overleaf.
- **Elsevier BSPC Word & PDF Deliverables:** `manuscript_bspc.docx` and `manuscript_bspc.pdf` fully updated.
