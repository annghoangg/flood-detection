import pandas as pd

prob_file = r"C:\Users\an\Desktop\dpl302m\kaggle\output\submissions\ensemble_fusionv3_clipft_densenet121_w244_prob.csv"
df_prob = pd.read_csv(prob_file)

# Threshold 1: 0.15 (Best for DenseNet121)
df_15 = df_prob.copy()
df_15['label'] = (df_15['label'] > 0.15).astype(int)
output_15 = r"C:\Users\an\Desktop\dpl302m\kaggle\output\submissions\ensemble_thresh_0.15.csv"
df_15.to_csv(output_15, index=False)
print(f"Created: {output_15}")

# Threshold 2: 0.30 (Best for ConvNeXt)
df_30 = df_prob.copy()
df_30['label'] = (df_30['label'] > 0.30).astype(int)
output_30 = r"C:\Users\an\Desktop\dpl302m\kaggle\output\submissions\ensemble_thresh_0.30.csv"
df_30.to_csv(output_30, index=False)
print(f"Created: {output_30}")
