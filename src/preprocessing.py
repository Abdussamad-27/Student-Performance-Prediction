
import pandas as pd
import numpy as np
import os

# 1. Load dataset
df = pd.read_csv("data/raw/StudentPerformanceFactors.csv")

print("Original Dataset Shape:", df.shape)

# 2. Select only required columns
selected_columns = [
    "Hours_Studied",
    "Attendance",
    "Previous_Scores",
    "Exam_Score"
]

df = df[selected_columns]

# 3. Remove duplicate records
df = df.drop_duplicates()

# 4. Handle missing values
# Remove rows where target value is missing
df = df.dropna(subset=["Exam_Score"])

# Fill missing input values with median
input_columns = [
    "Hours_Studied",
    "Attendance",
    "Previous_Scores"
]

for col in input_columns:
    df[col] = df[col].fillna(df[col].median())

# 5. Separate input features and target
X = df.drop("Exam_Score", axis=1)
y = df["Exam_Score"]

# 6. Create processed data folder if it doesn't exist
os.makedirs("data/processed", exist_ok=True)

# 7. Save processed dataset
df.to_csv(
    "data/processed/processed_student_data.csv",
    index=False
)

# 8. Display results
print("\nData preprocessing completed successfully!")

print("\nSelected Columns:")
print(df.columns.tolist())

print("\nProcessed Dataset Shape:", df.shape)

print("\nInput Features Shape:", X.shape)

print("\nTarget Shape:", y.shape)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:", df.duplicated().sum())

print("\nProcessed Dataset Preview:")
print(df.head())

print("\nProcessed dataset saved successfully!")
