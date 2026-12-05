# 3D Brain MRI Segmentation (Two-Track)

1. **Track 1 — Whole-Brain Tissue Segmentation:** `Background`, `CSF`, `GM`, `WM`, `Fat` (BrainWeb) using both **Fuzzy Entropy Clustering** (`FMFCM` & `FCMGsLE`) and **3D SegResNet**.
2. **Track 2 — Brain Tumor Segmentation:** `WT`, `TC`, `ET` (BraTS2021) using **3D SegResNet** with `DiceLoss(sigmoid=True)` + `BCEWithLogitsLoss`.

## Quick Start (Local — RTX 3050 4 GB VRAM)
```powershell
pip install -r requirements.txt
python data/download_brainweb.py
python -m train.train_tissue --profile local
python -m train.train_tumor --profile local --max_subjects 12
python -m eval.evaluate --profile local --max_subjects 12
python -m notebooks.visualize_slices --profile local --max_subjects 12
```

## Heavy Training on Kaggle (16 GB T4/P100 + Persistent Saving)
Save checkpoints (`last.pth`, `best.pth`) and `results/` to `/kaggle/working/` so they persist when you **Save & Run All** or download outputs, and pass `--resume` if a 12-hour session times out:
```bash
pip install -r requirements.txt
python data/download_brainweb.py --out_dir /kaggle/working/Datasets/BrainWeb
python -m train.train_tissue --profile kaggle --data_dir /kaggle/working/Datasets/BrainWeb --output_dir /kaggle/working/results/track1_tissue --resume
python -m train.train_tumor --profile kaggle --data_dir /kaggle/input/brats2021-training-data/BraTS2021_Training_Data --output_dir /kaggle/working/results/track2_tumor --resume
python -m eval.evaluate --profile kaggle
python -m notebooks.visualize_slices --profile kaggle
```

## University Lab GPU
```bash
python -m train.train_tissue --profile lab --resume
python -m train.train_tumor --profile lab --resume
```
