import os
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
np.random.seed(42)


csv_path = "breast_cancer.csv"
if os.path.exists(csv_path):
    df = pd.read_csv(csv_path)
    print(f"Loaded CSV from {csv_path}, shape = {df.shape}")
else:
    sk = load_breast_cancer()
    df = pd.DataFrame(sk.data, columns=sk.feature_names)
    df['diagnosis'] = np.where(sk.target==1, 'M', 'B')
    df.insert(0, 'id', range(1000, 1000 + len(df)))
    print(f"Using sklearn built-in dataset, constructed DataFrame shape = {df.shape}")

print("\n--- Head ---")
print(df.head())
print("\n--- Dtypes and missing values ---")
print(df.dtypes)
print(df.isna().sum().sort_values(ascending=False).head(10))


if 'diagnosis' in df.columns:
    if pd.api.types.is_numeric_dtype(df['diagnosis']):
        y_raw = df['diagnosis'].values
    else:
        #'B'->0, 'M'->1 
        df['diagnosis'] = df['diagnosis'].astype(str).str.upper().map({'B':0, 'M':1})
        if df['diagnosis'].isna().any():
            raise ValueError("Unexpected values in diagnosis column after mapping to 0/1.")
    y_raw = df['diagnosis'].values
else:
    raise ValueError("No 'diagnosis' column found in the dataset.")


if 'id' in df.columns:
    df = df.drop(columns=['id'])


before = len(df)
df = df.dropna().drop_duplicates()
after = len(df)
print(f"\nDropped {before-after} NA/duplicates")

X = df.drop(columns=['diagnosis']).values.astype(np.float64)
y = df['diagnosis'].values.astype(np.int64)

print(f"\nFeature matrix X shape: {X.shape}, y shape: {y.shape}, class distribution: {np.bincount(y)}")

X_train, X_temp, y_train, y_temp = train_test_split(X, y, train_size=0.70, stratify=y, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
print(f"Train/Val/Test shapes: {X_train.shape}/{X_val.shape}/{X_test.shape}")

scaler = StandardScaler()
scaler.fit(X_train)
X_train_s = scaler.transform(X_train)
X_val_s = scaler.transform(X_val)
X_test_s = scaler.transform(X_test)

