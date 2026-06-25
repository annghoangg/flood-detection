import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
import glob
import os

# 1. Load validation ground truth
gt_file = r"C:\Users\an\Desktop\dpl302m\kaggle\data\devset_images_gt.csv"
df_gt = pd.read_csv(gt_file)

# 2. Find validation probability files
val_files = glob.glob(r"C:\Users\an\Desktop\dpl302m\kaggle\output\submissions\cnn_*_val_prob.csv")
val_files.sort()

# Build validation matrix (X_val)
df_merged = df_gt.copy()
model_names = []

for f in val_files:
    name = os.path.basename(f).replace('_val_prob.csv', '')
    model_names.append(name)
    df = pd.read_csv(f)
    # Merge to ensure alignment
    df_merged = pd.merge(df_merged, df, on='id', suffixes=('', f'_{name}'))

# The first 'label' column is the true label
y_val = df_merged['label'].values

# The model predictions are the remaining columns
pred_cols = [c for c in df_merged.columns if c != 'id' and c != 'label']
X_val = df_merged[pred_cols].values

# 3. Train the Meta-Learner (Logistic Regression)
meta_model = LogisticRegression(class_weight='balanced')
meta_model.fit(X_val, y_val)

# 4. Print the learned weights (coefficients)
print("Learned Meta-Model Weights (Importance of each base model):")
for name, coef in zip(model_names, meta_model.coef_[0]):
    print(f"  {name}: {coef:.4f}")
print(f"  Intercept: {meta_model.intercept_[0]:.4f}")
print("-" * 50)

# 5. Predict on validation set to find optimal threshold
val_preds_prob = meta_model.predict_proba(X_val)[:, 1]

best_f1 = 0
best_thresh = 0.5
for thresh in np.linspace(0.01, 0.99, 99):
    preds = (val_preds_prob > thresh).astype(int)
    score = f1_score(y_val, preds)
    if score > best_f1:
        best_f1 = score
        best_thresh = thresh

print(f"Best Validation F1 Score: {best_f1:.4f} at Threshold: {best_thresh:.2f}")
print("-" * 50)

# 6. Apply to Test Set
test_files = [f.replace('_val_prob.csv', '_test_prob.csv') for f in val_files]

df_test_merged = pd.read_csv(test_files[0])[['id']]

for f in test_files:
    name = os.path.basename(f).replace('_test_prob.csv', '')
    df = pd.read_csv(f)
    df_test_merged = pd.merge(df_test_merged, df, on='id', suffixes=('', f'_{name}'))

pred_cols_test = [c for c in df_test_merged.columns if c != 'id']
X_test = df_test_merged[pred_cols_test].values

# Predict Test Probabilities
test_preds_prob = meta_model.predict_proba(X_test)[:, 1]

# Apply optimal threshold
test_preds_binary = (test_preds_prob > best_thresh).astype(int)

# Create final submission
df_final = df_test_merged[['id']].copy()
df_final['label'] = test_preds_binary

# Sort back to original if needed (though kaggle grader accepts any order)
output_file = r"C:\Users\an\Desktop\dpl302m\kaggle\output\submissions\stacked_ensemble_submission.csv"
df_final.to_csv(output_file, index=False)
print(f"Successfully generated pure Stacking submission: {output_file}")
