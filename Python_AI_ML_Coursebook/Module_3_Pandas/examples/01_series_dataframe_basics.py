"""
Module 3: Example 1 - Series and DataFrames Basics
=================================================
Master fundamental Pandas data structures.
"""

import pandas as pd
import numpy as np

print("=" * 70)
print("MODULE 3: PANDAS - SERIES AND DATAFRAMES BASICS")
print("=" * 70)

# ============================================================================
# 1. WHY PANDAS?
# ============================================================================

print("\n" + "=" * 70)
print("1. WHY PANDAS?")
print("=" * 70)

print("""
Pandas strengths over NumPy:
✓ Column and row labels (not just indices)
✓ Mixed data types in same structure
✓ Built-in data alignment
✓ Handles missing data (NaN)
✓ Time series support
✓ Powerful grouping and aggregation
✓ CSV/Excel/SQL integration
✓ Better for data analysis workflows
""")

# ============================================================================
# 2. SERIES BASICS
# ============================================================================

print("\n" + "=" * 70)
print("2. SERIES BASICS")
print("=" * 70)

# Create Series from list
print("\n--- Create Series from List ---")
s = pd.Series([10, 20, 30, 40, 50])
print(s)
print(f"Type: {type(s)}")
print(f"Shape: {s.shape}")
print(f"Index: {s.index.tolist()}")

# Create Series with custom index
print("\n--- Series with Custom Index ---")
s = pd.Series([10, 20, 30, 40, 50], index=['a', 'b', 'c', 'd', 'e'])
print(s)
print(f"Access by label: s['c'] = {s['c']}")
print(f"Access by position: s.iloc[2] = {s.iloc[2]}")

# Create Series from dictionary
print("\n--- Create Series from Dictionary ---")
data = {'Alice': 85, 'Bob': 92, 'Charlie': 78, 'David': 95}
s = pd.Series(data)
print(s)

# Create Series from values with different data types
print("\n--- Mixed Data Types ---")
s = pd.Series([1, 'hello', 3.14, True, None])
print(s)
print(f"Data type: {s.dtype}")

# Series attributes
print("\n--- Series Attributes ---")
s = pd.Series([10, 20, 30, 40, 50], index=['a', 'b', 'c', 'd', 'e'])
print(f"Name: {s.name}")
print(f"Values: {s.values}")
print(f"Index: {s.index.tolist()}")
print(f"Size: {s.size}")
print(f"Dtype: {s.dtype}")

# ============================================================================
# 3. SERIES OPERATIONS
# ============================================================================

print("\n" + "=" * 70)
print("3. SERIES OPERATIONS")
print("=" * 70)

# Arithmetic operations
print("\n--- Arithmetic Operations ---")
s1 = pd.Series([1, 2, 3, 4], index=['a', 'b', 'c', 'd'])
s2 = pd.Series([10, 20, 30, 40], index=['a', 'b', 'c', 'd'])
print(f"s1: {s1.values}")
print(f"s2: {s2.values}")
print(f"s1 + s2: {(s1 + s2).values}")
print(f"s1 * s2: {(s1 * s2).values}")

# Series methods
print("\n--- Series Methods ---")
s = pd.Series([3, 1, 4, 1, 5, 9, 2, 6])
print(f"Series: {s.values}")
print(f"Sum: {s.sum()}")
print(f"Mean: {s.mean()}")
print(f"Median: {s.median()}")
print(f"Min: {s.min()}, Max: {s.max()}")
print(f"Std Dev: {s.std():.2f}")
print(f"Count: {s.count()}")

# Filtering
print("\n--- Series Filtering ---")
s = pd.Series([10, 20, 30, 40, 50], index=['a', 'b', 'c', 'd', 'e'])
print(f"Original: {s.values}")
filtered = s[s > 25]
print(f"Values > 25: {filtered.values}")

# ============================================================================
# 4. DATAFRAME BASICS
# ============================================================================

print("\n" + "=" * 70)
print("4. DATAFRAME BASICS")
print("=" * 70)

# Create from dictionary
print("\n--- Create from Dictionary ---")
data = {
    'Name': ['Alice', 'Bob', 'Charlie', 'David'],
    'Age': [25, 30, 35, 28],
    'Salary': [50000, 60000, 75000, 55000]
}
df = pd.DataFrame(data)
print(df)

# Create from lists/arrays
print("\n--- Create from Lists ---")
df = pd.DataFrame(
    [[1, 2, 3], [4, 5, 6], [7, 8, 9]],
    columns=['A', 'B', 'C'],
    index=['row1', 'row2', 'row3']
)
print(df)

# Create from numpy array
print("\n--- Create from NumPy Array ---")
arr = np.arange(12).reshape(3, 4)
df = pd.DataFrame(arr, columns=['A', 'B', 'C', 'D'])
print(df)

# ============================================================================
# 5. DATAFRAME STRUCTURE AND ATTRIBUTES
# ============================================================================

print("\n" + "=" * 70)
print("5. DATAFRAME STRUCTURE AND ATTRIBUTES")
print("=" * 70)

data = {
    'Name': ['Alice', 'Bob', 'Charlie', 'David'],
    'Age': [25, 30, 35, 28],
    'Salary': [50000, 60000, 75000, 55000]
}
df = pd.DataFrame(data)

print("\n--- Basic Info ---")
print(f"Shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")
print(f"Index: {df.index.tolist()}")
print(f"Size: {df.size}")

print("\n--- Data Types ---")
print(df.dtypes)

print("\n--- Memory Usage ---")
print(df.memory_usage(deep=True))

print("\n--- Basic Statistics ---")
print(df.describe())

print("\n--- First/Last Rows ---")
print("First 2 rows:")
print(df.head(2))
print("\nLast 2 rows:")
print(df.tail(2))

# ============================================================================
# 6. ACCESSING DATA
# ============================================================================

print("\n" + "=" * 70)
print("6. ACCESSING DATA")
print("=" * 70)

data = {
    'Name': ['Alice', 'Bob', 'Charlie', 'David'],
    'Age': [25, 30, 35, 28],
    'Salary': [50000, 60000, 75000, 55000]
}
df = pd.DataFrame(data)

# Column access
print("\n--- Column Access ---")
print("df['Name']:")
print(df['Name'])

print("\ndf[['Name', 'Age']]:")
print(df[['Name', 'Age']])

# Row access
print("\n--- Row Access (iloc - integer position) ---")
print("df.iloc[1]:")
print(df.iloc[1])

print("\ndf.iloc[1:3]:")
print(df.iloc[1:3])

# Label-based access
print("\n--- Label-based Access (loc) ---")
print("df.loc[1]:")
print(df.loc[1])

print("\ndf.loc[[0, 2]]:")
print(df.loc[[0, 2]])

# Single element access
print("\n--- Single Element Access ---")
print(f"df.at[1, 'Name']: {df.at[1, 'Name']}")
print(f"df.iat[1, 0]: {df.iat[1, 0]}")

# ============================================================================
# 7. FILTERING AND SELECTION
# ============================================================================

print("\n" + "=" * 70)
print("7. FILTERING AND SELECTION")
print("=" * 70)

data = {
    'Name': ['Alice', 'Bob', 'Charlie', 'David'],
    'Age': [25, 30, 35, 28],
    'Salary': [50000, 60000, 75000, 55000]
}
df = pd.DataFrame(data)

# Boolean filtering
print("\n--- Boolean Filtering ---")
print("Age > 28:")
print(df[df['Age'] > 28])

print("\nName starts with 'C':")
print(df[df['Name'].str.startswith('C')])

# Multiple conditions
print("\n--- Multiple Conditions ---")
print("Age > 28 AND Salary > 55000:")
print(df[(df['Age'] > 28) & (df['Salary'] > 55000)])

print("\nAge > 28 OR Salary < 55000:")
print(df[(df['Age'] > 28) | (df['Salary'] < 55000)])

# ============================================================================
# 8. ADDING AND MODIFYING COLUMNS
# ============================================================================

print("\n" + "=" * 70)
print("8. ADDING AND MODIFYING COLUMNS")
print("=" * 70)

data = {
    'Name': ['Alice', 'Bob', 'Charlie', 'David'],
    'Age': [25, 30, 35, 28],
    'Salary': [50000, 60000, 75000, 55000]
}
df = pd.DataFrame(data).copy()

# Add new column
print("\n--- Add New Column ---")
df['Bonus'] = [5000, 6000, 7500, 5500]
print(df)

# Add derived column
print("\n--- Add Derived Column ---")
df['Total'] = df['Salary'] + df['Bonus']
print(df)

# Add constant column
print("\n--- Add Constant Column ---")
df['Year'] = 2024
print(df.head(2))

# Modify existing column
print("\n--- Modify Column ---")
df['Age'] = df['Age'] + 1
print(df)

# ============================================================================
# 9. HANDLING MISSING DATA
# ============================================================================

print("\n" + "=" * 70)
print("9. HANDLING MISSING DATA")
print("=" * 70)

# Create DataFrame with missing values
data = {
    'Name': ['Alice', 'Bob', None, 'David'],
    'Age': [25, np.nan, 35, 28],
    'Salary': [50000, 60000, None, 55000]
}
df = pd.DataFrame(data)

print("\n--- DataFrame with Missing Values ---")
print(df)

print("\n--- Identify Missing Values ---")
print("isnull():")
print(df.isnull())

print("\nnotnull():")
print(df.notnull())

print("\n--- Count Missing Values ---")
print(f"Total missing: {df.isnull().sum().sum()}")
print(f"Missing per column:\n{df.isnull().sum()}")

print("\n--- Drop Missing Values ---")
df_clean = df.dropna()
print("After dropna():")
print(df_clean)

print("\n--- Fill Missing Values ---")
df_filled = df.fillna({'Age': 0, 'Salary': 55000})
print("After fillna():")
print(df_filled)

# ============================================================================
# 10. PRACTICAL EXAMPLES
# ============================================================================

print("\n" + "=" * 70)
print("10. PRACTICAL EXAMPLES")
print("=" * 70)

# Example 1: Student grades
print("\n--- Example 1: Student Grades ---")
grades = pd.DataFrame({
    'Student': ['Alice', 'Bob', 'Charlie', 'David'],
    'Math': [85, 92, 78, 95],
    'English': [88, 85, 92, 89],
    'Science': [91, 88, 85, 94]
})
grades['Average'] = grades[['Math', 'English', 'Science']].mean(axis=1)
print(grades)
print(f"\nTop student: {grades.loc[grades['Average'].idxmax(), 'Student']}")

# Example 2: Sales data
print("\n--- Example 2: Sales Analysis ---")
sales = pd.DataFrame({
    'Product': ['A', 'B', 'C', 'A', 'B', 'C'],
    'Quarter': ['Q1', 'Q1', 'Q1', 'Q2', 'Q2', 'Q2'],
    'Revenue': [10000, 12000, 8000, 11000, 13000, 9000]
})
print(sales)
print(f"\nTotal Revenue: ${sales['Revenue'].sum():,.0f}")
print(f"\nBy Product:\n{sales.groupby('Product')['Revenue'].sum()}")

# Example 3: Data validation
print("\n--- Example 3: Data Validation ---")
data = {
    'ID': [1, 2, 3, 4, 5],
    'Age': [25, 150, 30, 28, -5],
    'Email': ['alice@x.com', 'bob@x.com', None, 'david@x.com', 'eve@x.com']
}
df = pd.DataFrame(data)
print("Original:")
print(df)
print(f"\nInvalid ages: {((df['Age'] < 0) | (df['Age'] > 120)).sum()}")
print(f"Missing emails: {df['Email'].isnull().sum()}")

print("\n" + "=" * 70)
print("✓ Module 3 Example 1 Completed!")
print("=" * 70)
