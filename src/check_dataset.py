import pandas as pd

# Load dataset
df = pd.read_csv("data/raw/StudentPerformanceFactors.csv")

# Display first five rows
print(df.head())

# Check number of rows and columns
print("\nDataset Shape:")
print(df.shape)

# Display column names
print("\nColumn Names:")
print(df.columns.tolist())

# Check dataset information
print("\nDataset Information:")
df.info()

# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())