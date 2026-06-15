"""
Module 3: Example 2 - Data Cleaning and Preparation
===================================================
Master data cleaning, transformation, and preparation techniques.
"""

import pandas as pd
import numpy as np

print("=" * 70)
print("MODULE 3: DATA CLEANING AND PREPARATION")
print("=" * 70)

# ============================================================================
# 1. HANDLING DUPLICATES
# ============================================================================

print("\n" + "=" * 70)
print("1. HANDLING DUPLICATES")
print("=" * 70)

# Create DataFrame with duplicates
data = {
    'Name': ['Alice', 'Bob', 'Charlie', 'Alice', 'David', 'Bob'],
    'Age': [25, 30, 35, 25, 28, 30],
    'Score': [85, 92, 78, 85, 95, 91]
}
df = pd.DataFrame(data)

print("\n--- Original DataFrame ---")
print(df)

print("\n--- Identify Duplicates ---")
print("Full row duplicates:")
print(df.duplicated())

print("\nKeep first occurrence:")
print(df.duplicated(keep='first'))

print("\nBased on specific columns:")
print(df.duplicated(subset=['Name'], keep=False))

print("\n--- Remove Duplicates ---")
df_clean = df.drop_duplicates()
print("After drop_duplicates():")
print(df_clean)

df_clean = df.drop_duplicates(subset=['Name'], keep='first')
print("\nKeep first Name occurrence:")
print(df_clean)

# ============================================================================
# 2. DATA TYPE CONVERSION
# ============================================================================

print("\n" + "=" * 70)
print("2. DATA TYPE CONVERSION")
print("=" * 70)

data = {
    'ID': ['1', '2', '3', '4'],
    'Price': ['10.5', '20.3', '15.8', '25.1'],
    'Active': ['True', 'False', 'True', 'False']
}
df = pd.DataFrame(data)

print("\n--- Original Data Types ---")
print(df.dtypes)
print(df)

print("\n--- Convert to Numeric ---")
df['ID'] = pd.to_numeric(df['ID'])
df['Price'] = pd.to_numeric(df['Price'])
print(df.dtypes)

print("\n--- Convert to Boolean ---")
df['Active'] = df['Active'].astype(bool)
print(df.dtypes)

print("\n--- Convert to Category ---")
df['Category'] = pd.Categorical(['A', 'B', 'A', 'C'])
print(df.dtypes)

# ============================================================================
# 3. HANDLING OUTLIERS
# ============================================================================

print("\n" + "=" * 70)
print("3. HANDLING OUTLIERS")
print("=" * 70)

data = {
    'Temperature': [20, 22, 21, 23, 100, 19, 22, 21],  # 100 is outlier
    'Humidity': [40, 45, 42, 48, 44, 100, 43, 44]  # 100 is outlier
}
df = pd.DataFrame(data)

print("\n--- Original Data ---")
print(df)

# IQR method
print("\n--- IQR Method for Outlier Detection ---")
Q1 = df['Temperature'].quantile(0.25)
Q3 = df['Temperature'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 * IQR
upper_bound = Q3 + 1.5 * IQR

print(f"Q1: {Q1}, Q3: {Q3}, IQR: {IQR}")
print(f"Bounds: [{lower_bound}, {upper_bound}]")

outliers = df[(df['Temperature'] < lower_bound) | (df['Temperature'] > upper_bound)]
print(f"\nOutliers:\n{outliers}")

# Remove outliers
df_clean = df[(df['Temperature'] >= lower_bound) & (df['Temperature'] <= upper_bound)]
print(f"\nAfter removing outliers:\n{df_clean}")

# Z-score method
print("\n--- Z-Score Method ---")
z_scores = np.abs((df['Temperature'] - df['Temperature'].mean()) / df['Temperature'].std())
print(f"Z-scores: {z_scores.values}")

outliers = df[z_scores > 3]
print(f"Outliers (|z| > 3): {outliers}")

# ============================================================================
# 4. STRING OPERATIONS
# ============================================================================

print("\n" + "=" * 70)
print("4. STRING OPERATIONS")
print("=" * 70)

data = {
    'Name': ['alice smith', 'bob johnson', 'charlie brown'],
    'Email': ['ALICE@EMAIL.COM', 'bob@EMAIL.COM', 'CHARLIE@EMAIL.COM'],
    'City': ['new york', 'los angeles', 'chicago']
}
df = pd.DataFrame(data)

print("\n--- Original ---")
print(df)

print("\n--- String Methods ---")
df['Name_Upper'] = df['Name'].str.upper()
df['Email_Lower'] = df['Email'].str.lower()
df['City_Title'] = df['City'].str.title()
print(df)

print("\n--- String Splitting ---")
df['First_Name'] = df['Name'].str.split().str[0]
df['Last_Name'] = df['Name'].str.split().str[1]
print(df[['Name', 'First_Name', 'Last_Name']])

print("\n--- String Matching ---")
print("Names containing 'a':")
print(df[df['Name'].str.contains('a', case=False)])

print("\nEmails starting with 'b':")
print(df[df['Email'].str.startswith('B', na=False)])

print("\n--- String Replacement ---")
df['Email_Anon'] = df['Email'].str.replace('@.*', '@***', regex=True)
print(df[['Email', 'Email_Anon']])

# ============================================================================
# 5. DATE AND TIME OPERATIONS
# ============================================================================

print("\n" + "=" * 70)
print("5. DATE AND TIME OPERATIONS")
print("=" * 70)

data = {
    'Date': ['2024-01-15', '2024-02-20', '2024-03-10', '2024-04-05'],
    'Amount': [100, 200, 150, 300]
}
df = pd.DataFrame(data)

print("\n--- Original ---")
print(df)
print(f"Date dtype: {df['Date'].dtype}")

print("\n--- Convert to Datetime ---")
df['Date'] = pd.to_datetime(df['Date'])
print(df)
print(f"Date dtype: {df['Date'].dtype}")

print("\n--- Extract Date Components ---")
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
df['DayOfWeek'] = df['Date'].dt.day_name()
print(df)

print("\n--- Date Calculations ---")
df['DaysAgo'] = (pd.Timestamp.now() - df['Date']).dt.days
print(df[['Date', 'DaysAgo']])

# ============================================================================
# 6. NORMALIZATION AND SCALING
# ============================================================================

print("\n" + "=" * 70)
print("6. NORMALIZATION AND SCALING")
print("=" * 70)

data = {
    'Age': [25, 30, 35, 28, 45],
    'Salary': [50000, 60000, 75000, 55000, 100000],
    'Score': [85, 92, 78, 95, 88]
}
df = pd.DataFrame(data)

print("\n--- Original Data ---")
print(df)

print("\n--- Min-Max Normalization (0-1) ---")
df_norm = (df - df.min()) / (df.max() - df.min())
print(df_norm.round(3))

print("\n--- Standardization (Z-score) ---")
df_std = (df - df.mean()) / df.std()
print(df_std.round(3))

print("\n--- Log Scaling ---")
df_log = np.log1p(df)
print(df_log.round(3))

# ============================================================================
# 7. BINNING AND CATEGORIZATION
# ============================================================================

print("\n" + "=" * 70)
print("7. BINNING AND CATEGORIZATION")
print("=" * 70)

data = {
    'Name': ['Alice', 'Bob', 'Charlie', 'David', 'Eve'],
    'Age': [25, 32, 48, 19, 55]
}
df = pd.DataFrame(data)

print("\n--- Original ---")
print(df)

print("\n--- Age Groups with cut() ---")
df['Age_Group'] = pd.cut(df['Age'], bins=[0, 20, 30, 40, 60],
                         labels=['Teen', 'Young Adult', 'Adult', 'Senior'])
print(df)

print("\n--- Quantile-based Binning with qcut() ---")
df['Age_Quantile'] = pd.qcut(df['Age'], q=2, labels=['Lower 50%', 'Upper 50%'])
print(df)

# ============================================================================
# 8. PIVOT TABLES AND RESHAPING
# ============================================================================

print("\n" + "=" * 70)
print("8. PIVOT TABLES AND RESHAPING")
print("=" * 70)

data = {
    'Month': ['Jan', 'Jan', 'Feb', 'Feb', 'Mar', 'Mar'],
    'Product': ['A', 'B', 'A', 'B', 'A', 'B'],
    'Sales': [100, 150, 120, 180, 140, 200]
}
df = pd.DataFrame(data)

print("\n--- Original ---")
print(df)

print("\n--- Pivot Table ---")
pivot = df.pivot_table(values='Sales', index='Month', columns='Product', aggfunc='sum')
print(pivot)

print("\n--- Melt (Unpivot) ---")
melted = pd.melt(pivot.reset_index(), id_vars='Month', var_name='Product', value_name='Sales')
print(melted)

# ============================================================================
# 9. COMBINING DATAFRAMES
# ============================================================================

print("\n" + "=" * 70)
print("9. COMBINING DATAFRAMES")
print("=" * 70)

df1 = pd.DataFrame({
    'ID': [1, 2, 3],
    'Name': ['Alice', 'Bob', 'Charlie'],
    'Department': ['Sales', 'IT', 'HR']
})

df2 = pd.DataFrame({
    'ID': [1, 2, 3],
    'Salary': [50000, 60000, 55000]
})

print("\n--- DataFrame 1 ---")
print(df1)
print("\n--- DataFrame 2 ---")
print(df2)

print("\n--- Merge (Join) ---")
merged = pd.merge(df1, df2, on='ID')
print(merged)

# Concatenate
df3 = pd.DataFrame({
    'ID': [4],
    'Name': ['David'],
    'Department': ['Marketing']
})

print("\n--- Concatenate ---")
combined = pd.concat([df1, df3], ignore_index=True)
print(combined)

# ============================================================================
# 10. PRACTICAL DATA CLEANING EXAMPLE
# ============================================================================

print("\n" + "=" * 70)
print("10. PRACTICAL DATA CLEANING EXAMPLE")
print("=" * 70)

print("\n--- Raw Sales Data ---")
raw_data = {
    'OrderID': ['001', '002', '001', '003', '004', '004'],
    'Date': ['2024-01-15', '2024-01-20', '2024-01-15', 'invalid', '2024-02-10', '2024-02-10'],
    'Product': ['apple', 'BANANA', 'apple', 'Cherry', 'date', 'DATE'],
    'Quantity': [5, '10', 8, -2, 15, 15],
    'Price': [1.5, 2.0, 1.5, 3.0, 2.5, 2.5]
}
df = pd.DataFrame(raw_data)
print(df)

print("\n--- Cleaning Steps ---")

# 1. Remove duplicates
df = df.drop_duplicates()
print("✓ Removed duplicates")

# 2. Fix data types
df['OrderID'] = pd.to_numeric(df['OrderID'])
df['Quantity'] = pd.to_numeric(df['Quantity'], errors='coerce')
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')

# 3. Remove invalid rows
df = df.dropna()
print("✓ Removed rows with invalid data")

# 4. Fix outliers
df = df[df['Quantity'] > 0]
print("✓ Removed negative quantities")

# 5. Standardize product names
df['Product'] = df['Product'].str.title()
print("✓ Standardized product names")

# 6. Add derived columns
df['Total'] = df['Quantity'] * df['Price']

print("\n--- Cleaned Data ---")
print(df)

print("\n" + "=" * 70)
print("✓ Module 3 Example 2 Completed!")
print("=" * 70)
