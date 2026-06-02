import pandas as pd
import numpy as np

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import KNNImputer

# Load Dataset
df = pd.read_csv("Telecom_Churn.csv")

# Missing Values
df.replace(" ", np.nan, inplace=True)

if 'TotalCharges' in df.columns:
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')

# Remove Duplicates
df = df.drop_duplicates()

# Encode for Imputation
df_encoded = df.copy()

for col in df_encoded.select_dtypes(include='object').columns:
    le = LabelEncoder()
    df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))

# KNN Imputer
imputer = KNNImputer(n_neighbors=5)

df_imputed = pd.DataFrame(
    imputer.fit_transform(df_encoded),
    columns=df_encoded.columns
)

# Outlier Removal (IQR)
numeric_cols = df_imputed.select_dtypes(include=np.number)

Q1 = numeric_cols.quantile(0.25)
Q3 = numeric_cols.quantile(0.75)

IQR = Q3 - Q1

df_clean = df_imputed[
    ~((numeric_cols < (Q1 - 1.5 * IQR)) |
      (numeric_cols > (Q3 + 1.5 * IQR))).any(axis=1)
]

# One Hot Encoding
df_final = pd.get_dummies(
    df_clean,
    drop_first=True
)

# Scaling
scaler = StandardScaler()

num_cols = df_final.select_dtypes(include=np.number).columns

df_final[num_cols] = scaler.fit_transform(
    df_final[num_cols]
)

# Log Transformation
for col in num_cols:
    if abs(df_final[col].skew()) > 1:
        min_val = df_final[col].min()

        if min_val <= -1:
            df_final[col] = df_final[col] - min_val + 1

        df_final[col] = np.log1p(df_final[col])

# Feature Selection
if 'customerID' in df_final.columns:
    df_final.drop('customerID',
                  axis=1,
                  inplace=True)

# Save Dataset
df_final.to_csv(
    "Preprocessed_Telecom_Churn.csv",
    index=False
)

print("Data Cleaning & Preprocessing Completed Successfully")
print("Final Shape:", df_final.shape)
