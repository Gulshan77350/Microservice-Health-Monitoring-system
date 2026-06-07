import pandas as pd

df = pd.read_csv("final_dataset.csv")

print(df["failure"].value_counts())
print(df.shape)