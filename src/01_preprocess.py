import pandas as pd

# Load the original dataset
df = pd.read_csv("data/creditcard.csv")

# Check dataset quality
print("Shape:", df.shape)

print("Missing values by column:\n",
      df.isnull().sum().sort_values(ascending=False).head(10))

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Preserve unscaled features to prevent data leakage
df_preprocessed = X.copy()
df_preprocessed["Class"] = y

# Save dataset
output_path = "data/creditcard_preprocessed.csv"
df_preprocessed.to_csv(output_path, index=False)

print(f"Preprocessing complete. Saved: {output_path}")