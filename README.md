# Morpho-Semantic Grade Group Prediction (MICCAI)

PyTorch implementation of a morphology-aware semantic evidence aggregation framework for prostate cancer Grade Group prediction from WSIs.

## Install
pip install -r requirements.txt

## Data format
CSV rows point to:
- features_path: .npy array [N,d]
- coords_path:   .npy array [N,2]
- label: int in {0..C-1}

## Concept anchors
Put anchors in `assets/concept_anchors.json`:
{"anchors": ["...", "..."]}

## Train
python train.py

## Notes
- IRM module is provided as a plug-in (`src/irm.py`).
- For full method fidelity, precompute per-patch Gabor descriptors and load them during training.
