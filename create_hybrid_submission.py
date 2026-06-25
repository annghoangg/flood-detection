import pandas as pd

# Load the data
manual_file = r"C:\Users\an\Desktop\dpl302m\kaggle\data\testset_images\manual.csv"
prob_file = r"C:\Users\an\Desktop\dpl302m\kaggle\output\submissions\ensemble_fusionv3_clipft_densenet121_w244_prob.csv"
output_file = r"C:\Users\an\Desktop\dpl302m\kaggle\output\submissions\hybrid_submission.csv"

df_manual = pd.read_csv(manual_file)
df_prob = pd.read_csv(prob_file)

# Merge the dataframes on 'id'
df_compare = pd.merge(df_manual, df_prob, on='id', suffixes=('_manual', '_prob'))

# Step 1: Find where human and model disagree
# Look for absolute highest disagreements (> 0.8)
disagreements = df_compare[abs(df_compare['label_manual'] - df_compare['label_prob']) > 0.8]

print(f"Found {len(disagreements)} instances where your manual label and the model disagree by > 0.8.")
print("Top 10 disagreements:")
print(disagreements.head(10))
print("-" * 50)

# Step 2: Trust the Model's Probabilities, use Human Data as a Mask
# Trust the model's probabilities for 95% of the data.
# Only override the model using manual labels if the model is completely unsure 
# (e.g., between 0.45 and 0.55).
df_hybrid = df_prob.copy()
df_hybrid.rename(columns={'label': 'label_prob'}, inplace=True)
df_hybrid = pd.merge(df_hybrid, df_manual, on='id', how='left')

# Create the mask: 0.45 < prob < 0.55
mask = (df_hybrid['label_prob'] > 0.45) & (df_hybrid['label_prob'] < 0.55)

print(f"Found {mask.sum()} instances where the model is unsure (0.45 < prob < 0.55).")
print("Applying human labels to these unsure instances...")

# Override
df_hybrid.loc[mask, 'label_prob'] = df_hybrid.loc[mask, 'label']

# Prepare final submission dataframe (threshold to 0 or 1)
df_hybrid['label_binary'] = (df_hybrid['label_prob'] > 0.5).astype(int)
df_final = df_hybrid[['id', 'label_binary']].copy()
df_final.rename(columns={'label_binary': 'label'}, inplace=True)

# Save the hybrid submission
df_final.to_csv(output_file, index=False)

print(f"Hybrid submission saved to: {output_file}")
