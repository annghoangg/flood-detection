import pandas as pd
import numpy as np
import glob
import os

# Load ground truth
gt_file = r"C:\Users\an\Desktop\dpl302m\kaggle\data\devset_images_gt.csv"
df_gt = pd.read_csv(gt_file)

# Find all val prob files
val_prob_files = glob.glob(r"C:\Users\an\Desktop\dpl302m\kaggle\output\submissions\*_val_prob.csv")

for val_file in val_prob_files:
    model_name = os.path.basename(val_file).replace('_val_prob.csv', '')
    df_prob = pd.read_csv(val_file)
    
    # Merge
    df_merged = pd.merge(df_gt, df_prob, on='id', suffixes=('_true', '_prob'))
    
    y_true = df_merged['label_true']
    y_prob = df_merged['label_prob']
    
    best_f1 = 0
    best_f1_thresh = 0.5
    best_acc = 0
    best_acc_thresh = 0.5
    
    for thresh in np.linspace(0.01, 0.99, 99):
        y_pred = (y_prob > thresh).astype(int)
        
        tp = np.sum((y_pred == 1) & (y_true == 1))
        fp = np.sum((y_pred == 1) & (y_true == 0))
        fn = np.sum((y_pred == 0) & (y_true == 1))
        tn = np.sum((y_pred == 0) & (y_true == 0))
        
        acc = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0
        
        if f1 > best_f1:
            best_f1 = f1
            best_f1_thresh = thresh
            
        if acc > best_acc:
            best_acc = acc
            best_acc_thresh = thresh
            
    print(f"Model: {model_name}")
    print(f"  Best F1-Score: {best_f1:.4f} at Threshold: {best_f1_thresh:.2f}")
    print(f"  Best Accuracy: {best_acc:.4f} at Threshold: {best_acc_thresh:.2f}")
    print("-" * 50)
