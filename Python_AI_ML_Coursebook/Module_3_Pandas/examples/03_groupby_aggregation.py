"""
Module 3: Example 3 - GroupBy and Aggregation
==============================================
Master grouping, aggregation, and data summarization.
"""

import pandas as pd
import numpy as np

print("=" * 70)
print("MODULE 3: GROUPBY AND AGGREGATION")
print("=" * 70)

# ============================================================================
# 1. BASIC GROUPBY
# ============================================================================

print("\n" + "=" * 70)
print("1. BASIC GROUPBY")
print("=" * 70)

data = {
    'Department': ['Sales', 'IT', 'Sales', 'HR', 'IT', 'Sales'],
    'Employee': ['Alice', 'Bob', 'Charlie', 'David', 'Eve', 'Frank'],
    'Salary': [50000, 60000, 55000, 52000, 65000, 58000]
}
df = pd.DataFrame(data)

print("\n--- Original DataFrame ---")
print(df)

print("\n--- Group by Department ---")
grouped = df.groupby('Department')
print(f"Type: {type(grouped)}")
print(f"Groups: {grouped.groups}")

print("\n--- Get Group Info ---")
for name, group in df.groupby('Department'):
    print(f"\n{name}:")
    print(group)

# ============================================================================
# 2. AGGREGATION FUNCTIONS
# ============================================================================

print("\n" + "=" * 70)
print("2. AGGREGATION FUNCTIONS")
print("=" * 70)

data = {
    'Category': ['A', 'B', 'A', 'B', 'A', 'B'],
    'Value1': [10, 20, 15, 25, 12, 30],
    'Value2': [100, 200, 150, 250, 120, 300]
}
df = pd.DataFrame(data)

print("\n--- Original DataFrame ---")
print(df)

print("\n--- Simple Aggregations ---")
print("Sum by category:")
print(df.groupby('Category')[['Value1', 'Value2']].sum())

print("\nMean by category:")
print(df.groupby('Category')[['Value1', 'Value2']].mean())

print("\nMin and Max:")
print("Min:")
print(df.groupby('Category')[['Value1', 'Value2']].min())
print("\nMax:")
print(df.groupby('Category')[['Value1', 'Value2']].max())

print("\n--- Multiple Aggregations ---")
agg_result = df.groupby('Category')[['Value1', 'Value2']].agg(['sum', 'mean', 'std'])
print(agg_result)

# ============================================================================
# 3. AGGREGATE WITH DICTIONARY
# ============================================================================

print("\n" + "=" * 70)
print("3. AGGREGATE WITH DICTIONARY")
print("=" * 70)

data = {
    'Department': ['Sales', 'IT', 'Sales', 'HR', 'IT', 'Sales'],
    'Employee': ['Alice', 'Bob', 'Charlie', 'David', 'Eve', 'Frank'],
    'Salary': [50000, 60000, 55000, 52000, 65000, 58000],
    'Performance': [8.5, 9.0, 8.0, 7.5, 9.2, 8.8]
}
df = pd.DataFrame(data)

print("\n--- DataFrame ---")
print(df)

print("\n--- Different Aggregations per Column ---")
agg_dict = {
    'Salary': ['mean', 'min', 'max'],
    'Performance': ['mean', 'std']
}
result = df.groupby('Department').agg(agg_dict)
print(result)

# ============================================================================
# 4. NAMED AGGREGATIONS
# ============================================================================

print("\n" + "=" * 70)
print("4. NAMED AGGREGATIONS")
print("=" * 70)

print("\n--- DataFrame ---")
print(df)

print("\n--- Named Aggregations ---")
result = df.groupby('Department').agg(
    AvgSalary=('Salary', 'mean'),
    MinSalary=('Salary', 'min'),
    MaxSalary=('Salary', 'max'),
    AvgPerformance=('Performance', 'mean')
)
print(result)

# ============================================================================
# 5. MULTIPLE GROUPBY LEVELS
# ============================================================================

print("\n" + "=" * 70)
print("5. MULTIPLE GROUPBY LEVELS")
print("=" * 70)

data = {
    'Year': [2022, 2022, 2022, 2023, 2023, 2023],
    'Quarter': ['Q1', 'Q1', 'Q2', 'Q1', 'Q2', 'Q2'],
    'Product': ['A', 'B', 'A', 'A', 'B', 'A'],
    'Sales': [100, 150, 120, 140, 180, 160]
}
df = pd.DataFrame(data)

print("\n--- Original DataFrame ---")
print(df)

print("\n--- Group by Multiple Columns ---")
result = df.groupby(['Year', 'Quarter'])['Sales'].sum()
print(result)

print("\n--- Three-level Grouping ---")
result = df.groupby(['Year', 'Quarter', 'Product'])['Sales'].sum()
print(result)

print("\n--- Hierarchical Index ---")
result = df.groupby(['Year', 'Quarter']).agg({'Sales': 'sum'})
print(result)
print(f"Index levels: {result.index.names}")

# ============================================================================
# 6. TRANSFORM AND FILTER
# ============================================================================

print("\n" + "=" * 70)
print("6. TRANSFORM AND FILTER")
print("=" * 70)

data = {
    'Department': ['Sales', 'IT', 'Sales', 'HR', 'IT', 'Sales'],
    'Salary': [50000, 60000, 55000, 52000, 65000, 58000]
}
df = pd.DataFrame(data)

print("\n--- Original DataFrame ---")
print(df)

print("\n--- Transform (return same shape) ---")
df['Dept_Avg'] = df.groupby('Department')['Salary'].transform('mean')
df['Salary_Diff'] = df['Salary'] - df['Dept_Avg']
print(df)

print("\n--- Filter Groups ---")
filtered = df.groupby('Department').filter(lambda x: len(x) > 1)
print("Departments with more than 1 employee:")
print(filtered)

print("\n--- Filter by Aggregate Condition ---")
filtered = df.groupby('Department').filter(lambda x: x['Salary'].mean() > 55000)
print("Departments with average salary > 55000:")
print(filtered)

# ============================================================================
# 7. PIVOT TABLES
# ============================================================================

print("\n" + "=" * 70)
print("7. PIVOT TABLES")
print("=" * 70)

data = {
    'Month': ['Jan', 'Jan', 'Feb', 'Feb', 'Mar', 'Mar'],
    'Region': ['North', 'South', 'North', 'South', 'North', 'South'],
    'Sales': [100, 120, 140, 160, 150, 180]
}
df = pd.DataFrame(data)

print("\n--- Original DataFrame ---")
print(df)

print("\n--- Basic Pivot Table ---")
pivot = df.pivot_table(values='Sales', index='Month', columns='Region')
print(pivot)

print("\n--- Pivot with Aggregation ---")
pivot = df.pivot_table(values='Sales', index='Month', columns='Region', aggfunc='sum')
print(pivot)

print("\n--- Multiple Aggregations ---")
pivot = df.pivot_table(values='Sales', index='Month', columns='Region', aggfunc=['sum', 'mean'])
print(pivot)

print("\n--- Margins (Totals) ---")
pivot = df.pivot_table(values='Sales', index='Month', columns='Region', margins=True)
print(pivot)

# ============================================================================
# 8. CROSSTAB
# ============================================================================

print("\n" + "=" * 70)
print("8. CROSSTAB")
print("=" * 70)

data = {
    'Gender': ['M', 'F', 'M', 'F', 'M', 'F'],
    'Category': ['A', 'A', 'B', 'B', 'A', 'B'],
    'Count': [10, 12, 15, 14, 11, 13]
}
df = pd.DataFrame(data)

print("\n--- Original DataFrame ---")
print(df)

print("\n--- Basic Crosstab ---")
ct = pd.crosstab(df['Gender'], df['Category'])
print(ct)

print("\n--- Crosstab with Values ---")
ct = pd.crosstab(df['Gender'], df['Category'], values=df['Count'], aggfunc='sum')
print(ct)

print("\n--- Crosstab with Margins ---")
ct = pd.crosstab(df['Gender'], df['Category'], values=df['Count'], aggfunc='sum', margins=True)
print(ct)

# ============================================================================
# 9. APPLYING CUSTOM FUNCTIONS
# ============================================================================

print("\n" + "=" * 70)
print("9. APPLYING CUSTOM FUNCTIONS")
print("=" * 70)

data = {
    'Department': ['Sales', 'IT', 'Sales', 'HR', 'IT', 'Sales'],
    'Salary': [50000, 60000, 55000, 52000, 65000, 58000]
}
df = pd.DataFrame(data)

print("\n--- Original DataFrame ---")
print(df)

print("\n--- Apply Custom Function ---")
def salary_range(group):
    return group['Salary'].max() - group['Salary'].min()

salary_range_per_dept = df.groupby('Department')['Salary'].apply(salary_range)
print("Salary range per department:")
print(salary_range_per_dept)

print("\n--- Apply with Lambda ---")
result = df.groupby('Department')['Salary'].apply(lambda x: f"${x.mean():,.0f}")
print("Average salary per department:")
print(result)

# ============================================================================
# 10. PRACTICAL EXAMPLES
# ============================================================================

print("\n" + "=" * 70)
print("10. PRACTICAL EXAMPLES")
print("=" * 70)

# Example 1: Sales Analysis
print("\n--- Example 1: Sales Analysis ---")
sales = pd.DataFrame({
    'Date': pd.date_range('2024-01-01', periods=12),
    'Region': ['North', 'South'] * 6,
    'Product': ['A', 'A', 'B', 'B', 'C', 'C'] * 2,
    'Revenue': [100, 120, 140, 160, 150, 180, 110, 130, 145, 165, 155, 185]
})
print(sales.head(6))

print("\nRevenue by Region:")
print(sales.groupby('Region')['Revenue'].sum())

print("\nRevenue by Product:")
print(sales.groupby('Product')['Revenue'].agg(['sum', 'mean', 'count']))

# Example 2: Customer Segmentation
print("\n--- Example 2: Customer Segmentation ---")
customers = pd.DataFrame({
    'CustomerID': [1, 2, 3, 4, 5, 6],
    'Segment': ['Premium', 'Standard', 'Premium', 'Standard', 'Premium', 'Standard'],
    'Purchase': [500, 200, 600, 150, 550, 180]
})
print(customers)

seg_analysis = customers.groupby('Segment').agg({
    'Purchase': ['sum', 'mean', 'count']
})
seg_analysis.columns = ['Total', 'Average', 'Count']
print("\nSegment Analysis:")
print(seg_analysis)

# Example 3: Time Series Aggregation
print("\n--- Example 3: Time Series Aggregation ---")
data = pd.DataFrame({
    'Date': pd.date_range('2024-01-01', periods=30),
    'Sales': np.random.randint(50, 150, 30)
})
data['Week'] = data['Date'].dt.isocalendar().week
print("First 10 rows:")
print(data.head(10))

print("\nWeekly sales:")
weekly = data.groupby('Week')['Sales'].agg(['sum', 'mean', 'count'])
print(weekly)

print("\n" + "=" * 70)
print("✓ Module 3 Example 3 Completed!")
print("=" * 70)
