<!--
File: todo.md
Tac dung: Theo doi 4 chien luoc cai thien pipeline Kaggle theo metric MAP@250.
Chien luoc: Tong hop TODO 1 den TODO 4.
Input can co: Code project hien tai, train co nhan, validation tu train split, predictions/checkpoints khi user tu chay.
Output tao ra: Checklist tien do, lenh chay de xuat, output ky vong cho tung chien luoc.
Lenh chay mau: python -m py_compile src/utils.py src/config.py src/train_mlp.py src/train_logreg.py src/predict.py src/train_fusion_mlp.py src/train_fusion_logreg.py src/train_fusion_lgbm.py src/predict_fusion.py src/train_clip_finetune.py src/train_cnn.py
-->

# Kaggle Pipeline Improvement TODO

Metric leaderboard chinh: `MAP@250`.

Nguyen tac thuc hien:

- Chi lam tung chien luoc mot.
- Hoan thanh TODO 1 va duoc xac nhan moi chuyen TODO 2.
- Hoan thanh TODO 2 va duoc xac nhan moi chuyen TODO 3.
- Hoan thanh TODO 3 va duoc xac nhan moi chuyen TODO 4.
- Khong tu y chay training/inference/evaluation script.
- Chi sua code hoac tao file, sau do ghi lenh de user tu chay.
- Giu backward compatibility toi da voi pipeline hien co.
- Tam thoi chua trien khai:
  - Two-stage reranking.
  - Prototype-based retrieval.
  - Pseudo-labeling.

## Trang Thai Tong Quan

| TODO | Chien luoc | Trang thai |
| --- | --- | --- |
| TODO 1 | Toi uu validation theo MAP@250 | Da hoan thanh |
| TODO 2 | K-Fold split va diagnostic loai K-Fold | Da trien khai code, cho user chay diagnostic |
| TODO 3 | Loss/objective uu tien ranking/positive | Chua bat dau |
| TODO 4 | Hard Negative Mining + Phase 2 fine-tuning | Chua bat dau |

## TODO 1 - Toi Uu Validation Theo MAP@250

Muc tieu:

- Them va chuan hoa metric `MAP@250`.
- Dua `MAP@250` vao validation logs.
- Cho phep checkpoint/model selection theo `MAP@250` thay vi chi F1/accuracy/loss.
- Khong xoa metric cu, giu threshold/F1 de pipeline cu van chay.

Da thuc hien:

- [x] Khao sat training loop, validation, metric, checkpoint, inference, submission.
- [x] Cap nhat `src/utils.py`:
  - `map_at_k(y_true, y_score, k=250)`.
  - `ranking_metrics_at_k(y_true, y_score, k=250)`.
  - `primary_metric_name()`.
  - `metric_value(...)`.
- [x] Cap nhat `src/config.py`:
  - `PRIMARY_METRIC = "map_at_250"`.
  - `MONITOR_METRIC = PRIMARY_METRIC`.
  - `MAP_K = 250`.
  - `MAP_SCORE_MODE = "binary"` de MAP@250 chinh tinh theo prediction 0/1 dung format Kaggle.
- [x] Cap nhat validation/checkpoint cho:
  - `src/train_mlp.py`.
  - `src/train_fusion_mlp.py`.
  - `src/train_clip_finetune.py`.
  - `src/train_cnn.py`.
  - `src/train_fusion_logreg.py`.
  - `src/train_fusion_lgbm.py`.
  - `src/train_logreg.py`.
- [x] Cap nhat model selection trong inference:
  - `src/predict.py`.
  - `src/predict_fusion.py`.

Can user kiem tra:

- [ ] Chay syntax check:

```powershell
python -m py_compile src/utils.py src/config.py src/train_mlp.py src/train_logreg.py src/predict.py src/train_fusion_mlp.py src/train_fusion_logreg.py src/train_fusion_lgbm.py src/predict_fusion.py src/train_clip_finetune.py src/train_cnn.py
```

- [ ] Chay mot pipeline training chinh, uu tien:

```powershell
python src/train_fusion_mlp.py
```

Output ky vong:

- Log validation co:
  - `MAP@250 (... binary ...)`.
  - `MAP@250 prob-rank` la metric phu de debug probability ranking, khong phai metric chinh.
  - `pos_val`.
  - `pos@250`.
  - `P@250`.
  - `monitor`.
- Checkpoint/bundle co:
  - `best_monitor`.
  - `primary_metric`.
  - cac field cu nhu `val_f1`, `best_threshold`.

Rui ro can theo doi:

- `train_fusion_lgbm.py` scan best iteration theo MAP@250 sau training nen co the cham hon.
- Chua runtime test vi yeu cau khong tu y chay script.

Dieu kien de chuyen TODO 2:

- User xac nhan syntax check pass.
- User xac nhan it nhat mot training pipeline log MAP@250 va save checkpoint dung.

## TODO 2 - K-Fold Split Va Diagnostic Loai K-Fold

Muc tieu:

- Ho tro cac split mode:
  - `stratified_kfold`.
  - `group_kfold`.
  - `stratified_group_kfold` neu sklearn ho tro.
- Them diagnostic de quyet dinh nen dung loai K-Fold nao.
- Luu fold assignment co the tai su dung.
- Training pipeline co the chay mot fold hoac toan bo folds.

Da thuc hien:

- [x] Tim cach project dang chia train/validation:
  - Cac pipeline chinh dang dung `StratifiedShuffleSplit` mot lan voi `config.VAL_SPLIT`.
  - `train_fusion_mlp.py` da duoc giu backward compatibility: khong truyen `--fold` thi van dung split cu.
- [x] Tao module split dung chung: `src/cv.py`.
- [x] Ho tro split mode:
  - `stratified_kfold`.
  - `group_kfold`.
  - `stratified_group_kfold` neu sklearn ho tro, fallback diagnostic sang `group_kfold` neu khong co.
- [x] Them diagnostic group columns:
  - `user_id`, `author_id`, `product_id`, `category_id`, `source_id`, `video_id`, `post_id`, `session_id`, `image_id`, `duplicate_id`, va cot tuong tu.
- [x] Them cac cot thuc te cua dataset Flickr:
  - `user_nsid`, `user_nickname`, `capture_device`, `license_name`, `image_url`, `title`, `description`, `text_hash`.
- [x] Kiem tra duplicate id/text:
  - duplicate `image_id`.
  - duplicate non-empty `text_hash`.
- [x] Bao cao voi moi group candidate:
  - unique groups.
  - sample trung binh/group.
  - group lon nhat.
  - group chi co 1 sample.
  - label distribution theo group neu co.
- [x] Kiem tra label distribution moi fold:
  - total.
  - positives.
  - negatives.
  - positive ratio.
- [x] Kiem tra group leakage khi dung group split.
- [x] Tao report goi y chien luoc CV.
- [x] Tich hop train theo fold it pha code nhat:
  - `python src/train_fusion_mlp.py --fold 0`.
  - checkpoint fold luu vao `outputs/checkpoints/fold_0/fusion_mlp.pt`.

Output goi y:

- `outputs/folds/fold_assignments.csv`.
- `outputs/folds/cv_diagnostic_report.txt`.
- `outputs/checkpoints/fold_0/...`.
- `outputs/checkpoints/fold_1/...`.

Lenh chay du kien sau khi trien khai:

```powershell
python src/analyze_cv_strategy.py
```

Can user kiem tra:

- [ ] Chay syntax check:

```powershell
python -m py_compile src/cv.py src/analyze_cv_strategy.py src/config.py src/train_fusion_mlp.py
```

- [ ] Chay diagnostic tao fold assignment:

```powershell
python src/analyze_cv_strategy.py
```

- [ ] Doc report:

```powershell
Get-Content outputs/folds/cv_diagnostic_report.txt
```

- [ ] Neu report hop ly, chay thu mot fold training chinh:

```powershell
python src/train_fusion_mlp.py --fold 0
```

Output ky vong:

- `outputs/folds/fold_assignments.csv`.
- `outputs/folds/cv_diagnostic_report.txt`.
- Neu train fold 0:
  - `outputs/checkpoints/fold_0/fusion_mlp.pt`.
  - `outputs/submissions/submission_fusion_mlp_fold_0.csv`.

Dieu kien de chuyen TODO 3:

- User xac nhan syntax check pass.
- User xac nhan diagnostic tao report/fold assignment dung.
- User xac nhan it nhat mot fold training chay duoc va checkpoint co field `split`, `val_ids`, `best_monitor`, `primary_metric`.

## TODO 3 - Loss/Objective Uu Tien Ranking Va Positive

Muc tieu:

- Them option loss phu hop hon voi MAP@250.
- Bat dau it rui ro voi weighted BCE/focal loss.
- Chi them pairwise ranking loss neu tuong thich dataloader.

Can lam:

- [ ] Kiem tra loss hien tai.
- [ ] Them option chon loss qua config/argument.
- [ ] Giu loss cu van chay duoc.
- [ ] Ho tro:
  - `bce`.
  - `weighted_bce`.
  - `focal_loss`.
  - `pairwise_ranking_loss` neu kha thi.
- [ ] Weighted BCE:
  - cho phep set `pos_weight`.
  - neu khong truyen thi tinh `num_negative / num_positive`.
  - log `pos_weight`.
- [ ] Focal loss:
  - `alpha`.
  - `gamma`.
  - default `gamma = 2.0`.
- [ ] Pairwise ranking loss:
  - chi lam neu dataloader phu hop.
  - khong hack lam vo pipeline.
- [ ] Validation van dung `MAP@250` lam metric chinh.

Lenh chay du kien sau khi trien khai:

```powershell
python src/train_fusion_mlp.py
python src/train_fusion_mlp.py --loss weighted_bce
python src/train_fusion_mlp.py --loss focal_loss --focal-alpha 0.25 --focal-gamma 2.0
```

## TODO 4 - Hard Negative Mining + Phase 2 Fine-Tuning

Muc tieu:

- Phase 1 train binh thuong.
- Dung Phase 1 de tim hard negatives: label `0` nhung score cao.
- Phase 2 fine-tune tu best checkpoint Phase 1, khong train lai tu dau.
- Validation va checkpoint selection van theo `MAP@250`.

Can lam:

- [ ] Xac dinh checkpoint format/load path hien tai.
- [ ] Tao prediction validation/OOF sau Phase 1.
- [ ] Tao hard negative file:
  - input: dataframe co label + prediction score Phase 1 + fold id neu co.
  - output: `outputs/hard_negatives/fold_0_hard_negatives.csv`.
- [ ] Hard negative definition:
  - `label = 0`.
  - score cao nhat.
  - `top_n = 500` hoac `top_ratio = 0.05`.
- [ ] Phase 2 sampler/dataloader gom:
  - 25% positive.
  - 50% hard negative.
  - 25% random negative.
- [ ] Ho tro oversample positive neu positive qua it.
- [ ] Phase 2 load best checkpoint Phase 1.
- [ ] Phase 2 learning rate nho hon Phase 1.
- [ ] Phase 2 save checkpoint rieng, khong ghi de Phase 1.

Config/argument can them:

- `enable_hard_negative_mining`.
- `phase`.
- `phase1_checkpoint`.
- `hard_negative_file`.
- `hard_negative_top_n`.
- `hard_negative_top_ratio`.
- `phase2_lr`.
- `phase2_epochs`.
- `positive_ratio`.
- `hard_negative_ratio`.
- `random_negative_ratio`.

Output goi y:

- `outputs/checkpoints/fold_0/phase1_best.ckpt`.
- `outputs/checkpoints/fold_0/phase2_best.ckpt`.
- `outputs/hard_negatives/fold_0_hard_negatives.csv`.

Lenh chay du kien sau khi trien khai:

```powershell
# 1. Train phase 1
python src/train_fusion_mlp.py --phase phase1

# 2. Generate validation/OOF predictions
python src/predict_oof.py --phase1-checkpoint outputs/checkpoints/fold_0/phase1_best.ckpt

# 3. Generate hard negatives
python src/generate_hard_negatives.py --fold 0 --top-n 500

# 4. Train phase 2 from phase 1 checkpoint
python src/train_fusion_mlp.py --phase phase2 --phase1-checkpoint outputs/checkpoints/fold_0/phase1_best.ckpt --hard-negative-file outputs/hard_negatives/fold_0_hard_negatives.csv

# 5. Validate phase 2
python src/validate_checkpoint.py --checkpoint outputs/checkpoints/fold_0/phase2_best.ckpt
```
