# Flood Detection – CLIP Multimodal Pipeline

## Mục tiêu
Binary classification: phát hiện ảnh/bài đăng có liên quan đến lũ lụt (`label=1`) hay không (`label=0`).

## Cấu trúc Project

```
kaggle_compe/
├── data/
│   ├── devset_images/devset_images/       # Ảnh train (10,448 ảnh)
│   ├── testset_images/testset_images/     # Ảnh test  (2,602 ảnh)
│   ├── devset_images_gt.csv              # Nhãn train: id, label
│   ├── devset_images_metadata.json       # Metadata train: title, desc, tags
│   └── test.csv                          # Metadata test: image_id, title, desc, tags
│
├── src/
│   ├── config.py                         # Tất cả đường dẫn & hyperparameter
│   ├── data.py                           # Load & chuẩn hóa dữ liệu
│   ├── utils.py                          # Seeding, metrics, threshold tuning
│   ├── extract_clip_embeddings.py        # Bước 1: Extract CLIP embeddings
│   ├── train_logreg.py                   # Bước 2a: Train Logistic Regression
│   ├── train_mlp.py                      # Bước 2b: Train MLP (PyTorch)
│   └── predict.py                        # Bước 3: Dự đoán & tạo submission
│
├── outputs/
│   ├── embeddings/                       # File .npy embeddings đã extract
│   ├── models/                           # Checkpoint model + scaler + threshold
│   └── submissions/                      # submission.csv
│
├── requirements.txt
└── README.md
```

## Pipeline

```
Ảnh → CLIP Image Encoder (frozen) → image_emb (512-d)
Text → CLIP Text Encoder  (frozen) → text_emb  (512-d)
                          ↓
         concat → X (1024-d)
                          ↓
          LogReg / MLP Classifier
                          ↓
              submission.csv
```

## Cài đặt

```bash
pip install -r requirements.txt
```

> **Lưu ý:** Bạn cần PyTorch được build với CUDA. Kiểm tra:
> ```bash
> python -c "import torch; print(torch.cuda.is_available())"
> ```

## Hướng dẫn chạy (theo thứ tự)

### Bước 1 – Extract CLIP embeddings (chạy 1 lần, lưu cache)
```bash
python src/extract_clip_embeddings.py
```
Kết quả lưu vào `outputs/embeddings/*.npy`. Các bước sau đọc từ đây, **không cần extract lại**.

---

### Bước 2a – Train Logistic Regression (baseline)
```bash
python src/train_logreg.py
```
In đầy đủ validation metrics và best threshold.

---

### Bước 2b – Train MLP (PyTorch)
```bash
python src/train_mlp.py
```
Early stopping theo validation F1, lưu best checkpoint.

---

### Bước 3 – Tạo submission
```bash
python src/predict.py
```
- So sánh val F1 của LogReg và MLP.
- Chọn model tốt hơn.
- Áp dụng threshold đã tuned.
- Ghi file `outputs/submissions/submission.csv`.

---

## Output cuối cùng

| File | Mô tả |
|------|-------|
| `outputs/embeddings/*.npy` | CLIP embeddings đã cache |
| `outputs/models/best_logreg.pkl` | Logistic Regression model |
| `outputs/models/scaler.pkl` | StandardScaler (dùng với LogReg) |
| `outputs/models/best_mlp.pt` | MLP state_dict |
| `outputs/models/logreg_threshold.pkl` | Best threshold của LogReg |
| `outputs/models/mlp_threshold.pkl` | Best threshold của MLP |
| `outputs/submissions/submission.csv` | File nộp Kaggle |

## Submission format

```
image_id,label
3483809003,1
3712805295,0
...
```

## Tuỳ chỉnh

Tất cả hyperparameter được tập trung tại `src/config.py`:
- `CLIP_MODEL_NAME` – thay bằng ViT-L/14 nếu muốn embedding mạnh hơn
- `MLP_LR`, `MLP_EPOCHS`, `MLP_PATIENCE` – điều chỉnh training schedule
- `EXTRACT_BATCH_SIZE` – giảm nếu OOM GPU
- `THRESHOLD_CANDIDATES` – mở rộng khoảng tìm kiếm threshold

---

## Important Things to Note for Retraining from Scratch

Since you are not copying the `outputs/` directory, you will need to regenerate your cache files, cross-validation splits, and features before training the models. Below is the checklist of parameters to note and the execution order for retraining.

### 1. Crucial Settings to Note (in `src/config.py`)

If you want to reproduce your exact previous results, verify that these values in `src/config.py` are preserved:

- Random Seed: `SEED = 42` (ensures identical data splits and model weight initialization).
- Validation Split: `VAL_SPLIT = 0.1` (10% validation holdout split size).
- Cross-Validation Split Mode: `CV_SPLIT_MODE = "stratified_kfold"` with `N_FOLDS = 5`.
- CLIP Encoder Backbone: `CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"`.
- Fine-Tuning Schedule (Approach 3):
  - Warmup Epochs (Head only): `2` (Learning Rate: `2e-4`)
  - Fine-Tuning Epochs (Head + last 2 encoder blocks): `6` (CLIP LR: `2e-6`, Head LR: `2e-4`)
- Ensemble Weights:
  - CLIP Only: `0.25`
  - Fusion Model: `0.45`
  - Fine-tuned CLIP: `0.30`

### 2. Step-by-Step Execution Guide to Retrain
Once you migrate your code to the new directory, follow this order to retrain and regenerate submissions:

**Phase A: Setup & Extraction**

1. Create and activate a new virtual environment, then install requirements:
```bash
python -m venv com
# Activate on Windows (cmd/Powershell):
.\com\Scripts\activate
pip install -r requirements.txt
```

2. Regenerate CLIP Embeddings (This generates `train_image_emb.npy` etc., which are required by the downstream training scripts):
```bash
python src/extract_clip_embeddings.py
```

3. Establish K-Fold Split Configuration (This writes the consistent split assignment file `fold_assignments.csv`):
```bash
python src/analyze_cv_strategy.py
```

4. Build Fusion Feature Matrices (Reads metadata/embeddings and generates the concatenated input features):
```bash
python src/build_fusion_matrix.py
```

**Phase B: Model Training**

5. Train Baseline Classifiers:
```bash
python src/train_logreg.py
python src/train_mlp.py
```

6. Train Fine-tuned CLIP Classifier (Approach 3):
```bash
python src/train_clip_finetune.py
```

7. Train LightGBM & MLP Fusion Models (Approach 2):
```bash
python src/train_fusion_lgbm.py
python src/train_fusion_mlp.py
```

**Phase C: Inference & Ensembling**

8. Generate individual predictions & create the final ensemble submission:
```bash
python src/predict.py
python src/predict_clip_finetune.py
python src/ensemble_with_finetuned.py
```
