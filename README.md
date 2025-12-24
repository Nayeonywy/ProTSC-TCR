

# ProTSC-TCR: Progressive Transfer for TCR Sequence-Structure Co-design



## 💡 Acknowledgement & Base Framework

This repository is built upon the official implementation of **[DiffAb: Diffusion-based Antibody Design](https://github.com/luost26/diffab)** (Luo et al., ICLR 2022).

**ProTSC-TCR** adapts the powerful SE(3)-equivariant diffusion model from DiffAb to the domain of **T-cell Receptors (TCRs)**. While preserving the core model architecture, we introduce key modifications to enable **Progressive Transfer Learning** and **Confidence-Aware Training**, allowing the model to learn effectively from mixed-quality data (experimental antibodies, predicted TCRs, and experimental TCRs).

## 📖 Introduction

**ProTSC-TCR** is a framework for the joint generation of TCR sequences and 3D structures given a target pMHC. Addressing the scarcity of solved TCR structures, we leverage the structural homology between antibodies and TCRs through a multi-stage training process.

The model employs an SE(3)-equivariant diffusion network that jointly models sequences, $C_\alpha$ coordinates, and residue orientations. By incorporating a **confidence weighting mechanism**, ProTSC-TCR can utilize large-scale AlphaFold-predicted structures without being misled by low-confidence regions.

## 🚀 Methodology

The core innovation lies in our **Three-Stage Progressive Transfer** strategy (as shown in Fig. 1a):

1.  **Level 1 (Antibody Pre-training):** 
    *   **Data:** Antibody-Antigen complexes from **SAbDab** (adapted to TCR numbering).
    *   **Goal:** Learn general immune receptor physics and loop geometry using the high-quality, abundant antibody data.
    
2.  **Level 2 (Confidence-Weighted Transfer):**
    *   **Data:** Large-scale TCR-pMHC pairs with **AlphaFold-predicted** structures.
    *   **Modification:** We modified the loss function to accept a **confidence weight** derived from pLDDT scores (specifically over the CDR3$\beta$ region). This ensures the model focuses on reliable structural motifs while down-weighting uncertain predictions.
    
3.  **Level 3 (Experimental Fine-tuning):**
    *   **Data:** Experimentally solved TCR-pMHC structures from **TCR3d**.
    *   **Goal:** Refine the model for precise TCR-specific structural features (Confidence set to 1.0).

## 🛠️ Modifications from DiffAb

We made the following specific changes to the original `DiffAb` codebase to support this workflow:

*   **Confidence-Aware Loss:** Modified `diffab/modules/diffusion/dpm_full.py` to accept per-sample or per-residue confidence weights during the forward pass, scaling the rotation and position losses accordingly.
*   **Data Loading:** Updated `diffab/datasets` to load external confidence files (JSON/CSV) derived from AlphaFold pLDDT scores.
*   **Transfer Logic:** Implemented training recipes to support transferring weights from Antibody-trained checkpoints to TCR datasets.

## 📦 Installation

Since this project is based on DiffAb, the environment requirements are similar.

```bash
# Clone the repository
git clone https://github.com/Nayeonywy/ProTSC-TCR.git
cd ProTSC-TCR

# Create environment (based on original DiffAb requirements)
conda create -n protsc_tcr python=3.8
conda activate protsc_tcr

# Install PyTorch
conda install pytorch torchvision torchaudio pytorch-cuda=11.8 -c pytorch -c nvidia

# Install dependencies
pip install -r requirements.txt
```

## 🧬 Usage

### 1. Training with Confidence Weights

To train Stage 2 (Predicted Data) using our modified confidence-aware mechanism, add the `confidence_path` to your config:

```yaml
# configs/train/stage2_tcr.yml
dataset:
  train:
    type: sabdab  # or your custom tcr dataset type
    confidence_path: ./data/tcr_predicted/confidence_scores.json # Maps PDB_ID -> Confidence Score
    ...
```

Run the training command (same as DiffAb):

```bash
python train.py configs/train/stage2_tcr.yml --resume_from checkpoints/stage1_antibody.pt
```

### 2. Inference / Design

To design a TCR CDR3 region for a specific pMHC:

```bash
python design_pdb.py \
    --target_pdb data/targets/target_pmhc.pdb \
    --heavy B --light A \
    --tag design_result \
    --config configs/test/design_tcr.yml
```

*(Note: We map TCR $\beta$ chain to 'Heavy' and $\alpha$ chain to 'Light' parameters for compatibility with the original DiffAb code structure.)*


