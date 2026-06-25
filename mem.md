# Tom tat project Kaggle - Flood Detection

## 1. Bai toan

Day la bai toan **phan loai nhi phan anh/bai dang co lien quan den lu lut hay khong**.

- `label = 1`: co lien quan den flood / flooding / inundation.
- `label = 0`: khong lien quan den lu lut.
- Dau vao gom **anh** va **metadata dang text** cua anh, vi du: title, description, user_tags.
- Dau ra can nop la file submission gom id anh va nhan du doan.
- Metric toi uu trong code la **F1-score**, threshold duoc tune tren validation set de toi da hoa F1.

## 2. Dataset dang duoc su dung

Thu muc du lieu chinh nam trong `data/`.

### Train

- File nhan: `data/devset_images_gt.csv`
- So dong co nhan dang duoc pipeline su dung: **5,280 mau**
- Phan bo nhan:
  - `label=0`: **3,360 mau**
  - `label=1`: **1,920 mau**
- Metadata train: `data/devset_images_metadata.json`
- Anh train: `data/devset_images/devset_images/`
- Luu y: thu muc anh train co nhieu file hon so mau co nhan, nhung pipeline train hien tai can theo `devset_images_gt.csv`.

### Test

- File test: `data/test.csv`
- So dong test dang duoc pipeline su dung: **1,320 mau**
- Anh test: `data/testset_images/testset_images/`
- Metadata test co cac truong nhu `image_id`, `title`, `description`, `user_tags`.

### Feature co san

Co cac feature thi giac trich xuat san trong:

`data/devset_images_features/devset_images_features/`

Bao gom cac nhom feature CSV:

- `acc.csv`
- `cedd.csv`
- `cl.csv`
- `eh.csv`
- `fcth.csv`
- `gabor.csv`
- `jcd.csv`
- `sc.csv`
- `tamura.csv`

## 3. Cach xu ly du lieu

### Xu ly text

Trong `src/data.py`, text dau vao cho CLIP duoc ghep tu:

```text
Title: ... Description: ... Tags: ...
```

Neu truong nao thieu thi bo qua. `user_tags` co the la list hoac chuoi, code deu chuyen ve text.

### Xu ly anh

Anh duoc resolve theo `image_id`, uu tien `.jpg`, sau do thu cac dinh dang khac nhu `.jpeg`, `.png`, `.gif`, `.bmp`, `.webp`.

### Chia train/validation

Tat ca huong train chinh dung:

- `StratifiedShuffleSplit`
- `test_size = 0.2`
- `random_state = 42`

Tuc la validation chiem 20% va giu ty le nhan gan tuong tu train.

## 4. Cac phuong phap dang co trong project

Project hien co 3 huong tiep can chinh.

### Approach 1: CLIP embedding + classifier

Pipeline:

```text
Anh  -> CLIP Image Encoder -> image embedding 512 chieu
Text -> CLIP Text Encoder  -> text embedding 512 chieu
Concat image + text        -> vector 1024 chieu
Classifier                 -> label flood / no-flood
```

Model CLIP su dung:

- `openai/clip-vit-base-patch32`
- Embedding moi modality: 512 chieu
- Sau concat: 1024 chieu
- CLIP o approach nay duoc dung nhu feature extractor frozen.

Classifier da co:

- Logistic Regression:
  - File train: `src/train_logreg.py`
  - Model: `outputs/models/best_logreg.pkl`
  - Co `StandardScaler`
  - `class_weight="balanced"`
  - Tune threshold tren validation.
- MLP PyTorch:
  - File train: `src/train_mlp.py`
  - Kien truc: `1024 -> 512 -> 256 -> 1`
  - Dropout: 0.3 va 0.2
  - Loss: `BCEWithLogitsLoss` voi `pos_weight`
  - Optimizer: `AdamW`
  - Early stopping theo validation F1
  - Model: `outputs/models/best_mlp.pt`

File embedding cache:

- `outputs/embeddings/train_image_emb.npy`
- `outputs/embeddings/train_text_emb.npy`
- `outputs/embeddings/test_image_emb.npy`
- `outputs/embeddings/test_text_emb.npy`

### Approach 2: Fusion feature matrix

Day la huong dung nhieu nguon feature hon, khong chi CLIP.

Fusion vector gom:

- CLIP image embedding: 512 chieu
- CLIP text embedding: 512 chieu
- Visual handcrafted/pre-extracted features: 1,015 chieu
- Metadata numeric features: 14 chieu
- Keyword features: 9 chieu

Tong cong:

- `X_train_fusion`: **5,280 x 2,062**
- `X_test_fusion`: **1,320 x 2,062**

File thong tin feature:

- `outputs/features/fusion_feature_info.json`

Xu ly trong fusion:

- Visual features: impute median + `RobustScaler`
- Metadata features: impute median + `RobustScaler`
- Keyword features: binary/count, khong scale
- Metadata gom cac feature nhu `has_title`, `has_description`, `text_length`, `num_tags`, `has_gps`, `latitude`, `longitude`, `year`, `month`, `capture_device_enc`
- Keyword gom cac nhom flood, rain, storm, water, disaster

Model fusion dang co:

- Logistic Regression Fusion:
  - File train: `src/train_fusion_logreg.py`
  - Grid search `C = [0.1, 0.5, 1.0, 2.0, 5.0]`
  - `class_weight="balanced"`
  - Model: `outputs/models/fusion_logreg.pkl`
- LightGBM Fusion:
  - File train: `src/train_fusion_lgbm.py`
  - Objective binary, GBDT
  - `learning_rate = 0.03`
  - `num_leaves = 31`
  - `subsample = 0.8`
  - `colsample_bytree = 0.8`
  - `scale_pos_weight` theo ty le class
  - Early stopping 50 rounds
  - Model: `outputs/models/fusion_lgbm.pkl`
- MLP Fusion:
  - File train: `src/train_fusion_mlp.py`
  - Kien truc: `2062 -> 1024 -> 256 -> 64 -> 1`
  - BatchNorm + ReLU + Dropout
  - Loss: `BCEWithLogitsLoss` voi `pos_weight`
  - Optimizer: `AdamW`
  - Scheduler: `CosineAnnealingLR`
  - Early stopping theo validation F1
  - Model: `outputs/models/fusion_mlp.pt`

Fusion ensemble:

- File: `src/ensemble_fusion.py`
- Ket hop:

```text
final_prob = 0.3 * prob_logreg + 0.4 * prob_lgbm + 0.3 * prob_mlp
```

Ket qua config hien tai:

- Logistic Regression Fusion val F1: **0.9133**, threshold **0.82**
- LightGBM Fusion val F1: **0.9486**, threshold **0.33**
- MLP Fusion val F1: **0.9407**, threshold **0.81**
- Fusion Ensemble val F1: **0.9449**, threshold **0.46**
- Best individual trong fusion config: **LightGBM**
- `src/predict_fusion.py` mac dinh doc `best_overall_model` trong
  `fusion_ensemble_config.json`; voi config hien tai se dung **LightGBM**.
  Neu muon ep dung fusion ensemble thi chay:

```bash
python src/predict_fusion.py --model ensemble
```

### Approach 3: Fine-tune CLIP

Day la huong fine-tune mot phan CLIP thay vi chi extract embedding frozen.

Model:

- Base model: `openai/clip-vit-base-patch32`
- Image encoder tao embedding 512 chieu
- Text encoder tao embedding 512 chieu
- Concat thanh 1024 chieu
- Them MLP classifier head:

```text
Linear(1024 -> 512) -> ReLU -> Dropout(0.3)
Linear(512 -> 128)  -> ReLU -> Dropout(0.2)
Linear(128 -> 1)
```

Training strategy:

- Warm-up 2 epoch: freeze CLIP, train classifier head.
- Fine-tune 6 epoch: unfreeze projection layers va last 2 blocks cua vision/text encoder.
- LR head: `2e-4`
- LR CLIP: `2e-6`
- Batch size: 16
- Gradient accumulation: 2, effective batch = 32
- Mixed precision fp16
- Gradient clipping max norm = 1.0
- Early stopping patience = 4
- Loss: `BCEWithLogitsLoss`, co xu ly class imbalance bang `pos_weight`

Artifact:

- Model: `outputs/models/clip_finetuned_best.pt`
- Config: `outputs/models/clip_finetuned_config.json`
- Submission: `outputs/submissions/submission_clip_finetuned.csv`

Ket qua config hien tai:

- Best threshold: **0.32**
- Best validation F1: **0.9630**

## 5. Ensemble tong hop 3 approach

File:

- `src/ensemble_with_finetuned.py`

Ket hop 3 nguon xac suat:

```text
final_prob = 0.25 * prob_clip_only
           + 0.45 * prob_fusion
           + 0.30 * prob_clip_finetuned
```

Trong do:

- Approach 1: CLIP embedding frozen + classifier
- Approach 2: Fusion feature matrix
- Approach 3: Fine-tuned CLIP

File xac suat can co:

- `outputs/predictions/prob_clip_only_val.npy`
- `outputs/predictions/prob_fusion_val.npy`
- `outputs/predictions/prob_clip_finetuned_val.npy`
- `outputs/predictions/prob_clip_only_test.npy`
- `outputs/predictions/prob_fusion_test.npy`
- `outputs/predictions/prob_clip_finetuned_test.npy`

File submission cuoi:

- `outputs/submissions/submission_final_ensemble.csv`
- `outputs/submissions/submission_final_ensemble_prob.csv`
- `outputs/submissions/submission_final_ensemble_binary.csv`

Ket qua validation tu saved probabilities hien tai:

- Final ensemble val F1: **0.9638**, threshold **0.47**
- Fine-tuned CLIP van la individual approach manh nhat, nhung final ensemble
  dang nhinh hon nhe tren validation.

## 6. Cac model/artifact dang ton tai

Trong `outputs/models/` dang co:

- `best_logreg.pkl`: Logistic Regression tren CLIP embedding
- `best_mlp.pt`: MLP tren CLIP embedding
- `scaler.pkl`: StandardScaler cho Logistic Regression CLIP-only
- `logreg_threshold.pkl`: threshold tot nhat cua LogReg CLIP-only
- `mlp_threshold.pkl`: threshold tot nhat cua MLP CLIP-only
- `fusion_logreg.pkl`: Logistic Regression tren fusion matrix
- `fusion_lgbm.pkl`: LightGBM tren fusion matrix
- `fusion_mlp.pt`: MLP tren fusion matrix
- `fusion_ensemble_config.json`: config ensemble cua 3 model fusion
- `clip_finetuned_best.pt`: checkpoint CLIP fine-tuned
- `clip_finetuned_config.json`: config va ket qua CLIP fine-tuned

## 7. Nhan xet nhanh ve trang thai hien tai

- Individual approach manh nhat theo validation F1 dang luu trong artifact la
  **Fine-tuned CLIP**, voi F1 khoang **0.9630**.
- Submission tong hop manh nhat theo saved validation probabilities hien tai la
  **Final ensemble**, voi F1 khoang **0.9638** va threshold **0.47**.
- Trong rieng fusion, **LightGBM Fusion** la model individual tot nhat, F1 khoang **0.9486**.
- Fusion ensemble hien tai co F1 **0.9449**, thap hon LightGBM rieng le trong config da luu.
- Pipeline co xu ly class imbalance bang `class_weight="balanced"`, `scale_pos_weight` hoac `pos_weight` tuy tung model.
- Tat ca threshold deu duoc tune trong khoang **0.10 den 0.89** de toi uu F1.

## 8. Lenh chay chinh

Trich CLIP embedding:

```bash
python src/extract_clip_embeddings.py
```

Train baseline CLIP-only:

```bash
python src/train_logreg.py
python src/train_mlp.py
python src/predict.py
```

Build va train fusion:

```bash
python src/build_fusion_matrix.py
python src/train_fusion_logreg.py
python src/train_fusion_lgbm.py
python src/train_fusion_mlp.py
python src/ensemble_fusion.py
python src/predict_fusion.py
```

Fine-tune CLIP:

```bash
python src/train_clip_finetune.py
python src/predict_clip_finetune.py
```

Ensemble cuoi cung:

```bash
python src/ensemble_with_finetuned.py
```

## 9. Quy uoc output prediction moi

Moi prediction CSV phai co dung 2 cot:

```csv
id,label
sample_id,0.734
sample_id_2,0
```

Quy uoc:

- Probability file: `label` la xac suat class 1.
- Hard-label / binary file: `label` la nhan cuoi cung `0` hoac `1`.
- Moi model nen luu ca 2 phien ban: probability va binary.
- Ensemble phai dung probability files, khong ensemble hard-label files.
- Tat ca prediction CSV trong workflow moi deu dung cot `id` va `label`.

CNN image-only pipeline moi:

- Train script: `src/train_cnn.py`
- Predict script: `src/predict_cnn.py`
- Dataset: `src/dataset_cnn.py`
- Helper prediction IO: `src/prediction_io.py`
- Ensemble chung CSV: `src/ensemble_predictions.py`

Backbone CNN dang ho tro:

- `resnet50`
- `efficientnet_b0`
- `densenet121`
- `convnext_tiny`
- `mobilenet_v3_large`

Lenh train CNN:

```bash
python src/train_cnn.py --backbone resnet50
python src/train_cnn.py --backbone efficientnet_b0
python src/train_cnn.py --backbone densenet121
python src/train_cnn.py --backbone convnext_tiny
python src/train_cnn.py --backbone mobilenet_v3_large
```

Lenh inference CNN:

```bash
python src/predict_cnn.py --backbone resnet50
python src/predict_cnn.py --backbone efficientnet_b0
python src/predict_cnn.py --backbone densenet121
python src/predict_cnn.py --backbone convnext_tiny
python src/predict_cnn.py --backbone mobilenet_v3_large
```

Output CNN:

- Validation probability: `outputs/submissions/cnn_<backbone>_val_prob.csv`
- Validation binary: `outputs/submissions/cnn_<backbone>_val_binary.csv`
- Test probability: `outputs/submissions/cnn_<backbone>_test_prob.csv`
- Test binary: `outputs/submissions/cnn_<backbone>_test_binary.csv`
- Checkpoint: `outputs/models/cnn_<backbone>.pt`
- Config: `outputs/models/cnn_<backbone>_config.json`

Luu y artifact cu:

- Code hien tai ghi CSV theo format `id,label`.
- Mot so file JSON nhu `cnn_resnet50_val_prob.json` trong `outputs/submissions/`
  la artifact tu workflow cu; workflow moi nen dung CSV.

Vi du ensemble CLIP + CNN:

```bash
python src/ensemble_predictions.py \
  --inputs outputs/submissions/submission_clip_only_prob.csv \
           outputs/submissions/submission_fusion_prob.csv \
           outputs/submissions/submission_clip_finetuned_prob.csv \
           outputs/submissions/cnn_resnet50_test_prob.csv \
  --weights 0.20 0.35 0.30 0.15 \
  --output-prefix outputs/submissions/ensemble_clip_cnn_resnet50
```

Neu muon tune threshold bang validation probability:

```bash
python src/ensemble_predictions.py \
  --val-inputs outputs/submissions/cnn_resnet50_val_prob.csv \
  --inputs outputs/submissions/cnn_resnet50_test_prob.csv \
  --output-prefix outputs/submissions/ensemble_cnn_resnet50
```
