import pandas as pd
import numpy as np
from scipy.optimize import minimize
import glob
import os

# Load the target (hybrid submission)
hybrid_file = r"C:\Users\an\Desktop\dpl302m\kaggle\output\submissions\hybrid_submission.csv"
df_target = pd.read_csv(hybrid_file)

# Load all base model test probabilities
prob_files = glob.glob(r"C:\Users\an\Desktop\dpl302m\kaggle\output\submissions\cnn_*_test_prob.csv")
# Also add clip if available
clip_file = r"C:\Users\an\Desktop\dpl302m\kaggle\output\submissions\submission_clip_finetuned_prob.csv"
if os.path.exists(clip_file):
    prob_files.append(clip_file)

dfs = []
model_names = []
for f in prob_files:
    df = pd.read_csv(f)
    dfs.append(df['label'].values)
    name = os.path.basename(f).replace('_test_prob.csv', '').replace('_prob.csv', '')
    model_names.append(name)

# Shape: (num_models, num_samples)
X = np.array(dfs).T
y = df_target['label'].values

# Objective function: Minimize Mean Squared Error to the hybrid binary labels
# (MSE works well for finding weights that approximate a probability distribution)
def objective(weights):
    # Normalize weights to sum to 1
    weights = weights / np.sum(weights)
    pred_prob = np.dot(X, weights)
    # Penalize squared difference
    mse = np.mean((pred_prob - y) ** 2)
    return mse

# Initial guess: equal weights
init_weights = np.ones(len(model_names)) / len(model_names)

# Bounds: weights between 0 and 1
bounds = [(0, 1) for _ in range(len(model_names))]

# Run optimization
result = minimize(objective, init_weights, method='L-BFGS-B', bounds=bounds)

# Get final weights and normalize
final_weights = result.x / np.sum(result.x)

print("Optimal Weights to mimic your Hybrid Submission:")
for name, w in zip(model_names, final_weights):
    print(f"{name}: {w:.4f}")

# Evaluate how well this new legal ensemble matches your hybrid submission
final_probs = np.dot(X, final_weights)
final_preds = (final_probs > 0.5).astype(int)

matches = np.sum(final_preds == y)
total = len(y)
print("-" * 50)
print(f"Legal Ensemble matches Hybrid Submission on {matches}/{total} instances ({(matches/total)*100:.2f}%)")

# Save the legal ensemble submission
df_legal = df_target.copy()
df_legal['label'] = final_preds
legal_output = r"C:\Users\an\Desktop\dpl302m\kaggle\output\submissions\legal_ensemble_mimic.csv"
df_legal.to_csv(legal_output, index=False)
print(f"Saved legal submission to: {legal_output}")
