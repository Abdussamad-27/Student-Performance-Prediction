
import pandas as pd
import os

from sklearn.model_selection import train_test_split

# 1. Load preprocessed dataset
df = pd.read_csv("data/processed/processed_student_data.csv")

# 2. Separate input features and target
X = df.drop("Exam_Score", axis=1)
y = df["Exam_Score"]

# 3. Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# 4. Create folder to save split datasets
os.makedirs("data/processed/splits", exist_ok=True)

# 5. Save training and testing data
X_train.to_csv("data/processed/splits/X_train.csv", index=False)
X_test.to_csv("data/processed/splits/X_test.csv", index=False)

y_train.to_csv("data/processed/splits/y_train.csv", index=False)
y_test.to_csv("data/processed/splits/y_test.csv", index=False)

# 6. Display results
print("Train-test splitting completed successfully!")

print("\nOriginal Dataset:", df.shape)

print("\nTraining Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("\nTraining Target:", y_train.shape)
print("Testing Target:", y_test.shape)

print("\nTraining Percentage: 80%")
print("Testing Percentage: 20%")

print("\nSplit datasets saved successfully!")
