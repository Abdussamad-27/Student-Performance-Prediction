# Import required libraries


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/raw/StudentPerformanceFactors.csv")

# Display dataset information
print("Dataset Shape:", df.shape)

print("\nStatistical Summary:")
print(df.describe())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nMissing Values:")
print(df.isnull().sum())

# Analyse the target variable

print("\nExam Score Statistics:")
print(df["Exam_Score"].describe())

# Distribution of exam scores
plt.figure(figsize=(8, 5))

sns.histplot(df["Exam_Score"], bins=20, kde=True)

plt.title("Distribution of Student Exam Scores")
plt.xlabel("Exam Score")
plt.ylabel("Number of Students")

plt.savefig("reports/exam_score_distribution.png")
plt.show()

# Study hours vs exam scores

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Hours_Studied",
    y="Exam_Score"
)

plt.title("Study Hours vs Exam Score")
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")

plt.savefig("reports/study_hours_vs_exam_score.png")
plt.show()

# Attendance vs exam scores

plt.figure(figsize=(8, 5))

sns.scatterplot(
    data=df,
    x="Attendance",
    y="Exam_Score"
)

plt.title("Attendance vs Exam Score")
plt.xlabel("Attendance")
plt.ylabel("Exam Score")

plt.savefig("reports/attendance_vs_exam_score.png")
plt.show()

# Correlation heatmap

numeric_df = df.select_dtypes(include="number")

plt.figure(figsize=(12, 8))

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Student Performance Correlation Heatmap")

plt.savefig("reports/correlation_heatmap.png")
plt.show()

