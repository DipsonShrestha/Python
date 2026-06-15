"""
Module 3: Example 5 - Practical Data Analysis Projects
=====================================================
Real-world data analysis workflows and case studies.
"""

import pandas as pd
import numpy as np

print("=" * 70)
print("MODULE 3: PRACTICAL DATA ANALYSIS PROJECTS")
print("=" * 70)

# ============================================================================
# PROJECT 1: CUSTOMER ANALYSIS
# ============================================================================

print("\n" + "=" * 70)
print("PROJECT 1: CUSTOMER ANALYSIS")
print("=" * 70)

# Simulate customer data
np.random.seed(42)
customers = pd.DataFrame({
    'CustomerID': range(1001, 1101),
    'JoinDate': pd.date_range('2023-01-01', periods=100, freq='D'),
    'Country': np.random.choice(['USA', 'UK', 'Canada', 'Australia'], 100),
    'TotalPurchase': np.random.normal(500, 200, 100).clip(50, 2000),
    'OrderCount': np.random.randint(1, 50, 100),
    'LastOrderDays': np.random.randint(1, 365, 100)
})

print("\n--- Customer Data ---")
print(customers.head(10))

print("\n--- Customer Lifetime Value (CLV) ---")
customers['CLV'] = customers['TotalPurchase']
customers['AvgOrderValue'] = customers['TotalPurchase'] / customers['OrderCount']
print(customers[['CustomerID', 'TotalPurchase', 'OrderCount', 'AvgOrderValue']].head(10))

print("\n--- Segment by CLV ---")
customers['Segment'] = pd.cut(customers['CLV'], 
                              bins=[0, 250, 750, 2000],
                              labels=['Low', 'Medium', 'High'])
print(customers.groupby('Segment').agg({
    'CustomerID': 'count',
    'CLV': ['mean', 'min', 'max']
}))

print("\n--- Geographic Analysis ---")
geo_analysis = customers.groupby('Country').agg({
    'CustomerID': 'count',
    'TotalPurchase': 'mean',
    'OrderCount': 'mean'
}).round(2)
geo_analysis.columns = ['Customers', 'AvgPurchase', 'AvgOrders']
print(geo_analysis)

print("\n--- Churn Risk ---")
customers['ChurnRisk'] = customers['LastOrderDays'] > 180
print(f"Customers at churn risk: {customers['ChurnRisk'].sum()} / {len(customers)}")
print(f"Churn rate: {customers['ChurnRisk'].sum() / len(customers) * 100:.1f}%")

# ============================================================================
# PROJECT 2: SALES PERFORMANCE
# ============================================================================

print("\n" + "=" * 70)
print("PROJECT 2: SALES PERFORMANCE")
print("=" * 70)

# Simulate sales data
np.random.seed(42)
sales = pd.DataFrame({
    'Date': pd.date_range('2024-01-01', periods=90),
    'Region': np.random.choice(['North', 'South', 'East', 'West'], 90),
    'Product': np.random.choice(['Product_A', 'Product_B', 'Product_C'], 90),
    'Quantity': np.random.randint(1, 50, 90),
    'UnitPrice': np.random.choice([10, 20, 30, 50], 90)
})

sales['Revenue'] = sales['Quantity'] * sales['UnitPrice']

print("\n--- Sales Data ---")
print(sales.head(10))

print("\n--- Total Sales by Region ---")
region_sales = sales.groupby('Region')['Revenue'].sum().sort_values(ascending=False)
print(region_sales)

print("\n--- Product Performance ---")
product_analysis = sales.groupby('Product').agg({
    'Revenue': ['sum', 'mean', 'count'],
    'Quantity': 'sum'
})
product_analysis.columns = ['Total_Revenue', 'Avg_Revenue', 'Orders', 'Total_Qty']
print(product_analysis)

print("\n--- Monthly Trend ---")
sales['Month'] = sales['Date'].dt.to_period('M')
monthly_sales = sales.groupby('Month')['Revenue'].sum()
print(monthly_sales)

print("\n--- Sales Growth Rate ---")
growth = monthly_sales.pct_change() * 100
print("Month-over-Month Growth (%):")
print(growth.round(2))

# ============================================================================
# PROJECT 3: INVENTORY MANAGEMENT
# ============================================================================

print("\n" + "=" * 70)
print("PROJECT 3: INVENTORY MANAGEMENT")
print("=" * 70)

# Simulate inventory data
inventory = pd.DataFrame({
    'SKU': ['SKU_001', 'SKU_002', 'SKU_003', 'SKU_004', 'SKU_005'] * 4,
    'Warehouse': ['NYC', 'LA', 'Chicago', 'Dallas'] * 5,
    'CurrentStock': np.random.randint(10, 1000, 20),
    'ReorderPoint': [50, 100, 75, 50, 100] * 4,
    'UnitCost': [10, 20, 15, 25, 30] * 4
})

print("\n--- Inventory Data ---")
print(inventory.head(10))

print("\n--- Stock Status ---")
inventory['Status'] = inventory.apply(
    lambda row: 'Reorder' if row['CurrentStock'] <= row['ReorderPoint'] else 'OK',
    axis=1
)
print(inventory[['SKU', 'Warehouse', 'CurrentStock', 'ReorderPoint', 'Status']])

print("\n--- Products Needing Reorder ---")
reorder = inventory[inventory['Status'] == 'Reorder']
print(reorder[['SKU', 'Warehouse', 'CurrentStock', 'ReorderPoint']])

print("\n--- Inventory Value ---")
inventory['InventoryValue'] = inventory['CurrentStock'] * inventory['UnitCost']
total_value = inventory['InventoryValue'].sum()
by_sku = inventory.groupby('SKU')['InventoryValue'].sum().sort_values(ascending=False)
print(f"Total Inventory Value: ${total_value:,.2f}")
print("\nValue by SKU:")
print(by_sku)

# ============================================================================
# PROJECT 4: EMPLOYEE PERFORMANCE
# ============================================================================

print("\n" + "=" * 70)
print("PROJECT 4: EMPLOYEE PERFORMANCE")
print("=" * 70)

# Simulate employee data
np.random.seed(42)
employees = pd.DataFrame({
    'EmployeeID': range(1, 51),
    'Name': [f'Employee_{i}' for i in range(1, 51)],
    'Department': np.random.choice(['Sales', 'IT', 'HR', 'Operations'], 50),
    'Salary': np.random.normal(60000, 15000, 50),
    'PerformanceScore': np.random.randint(1, 11, 50),
    'YearsService': np.random.randint(0, 20, 50)
})

print("\n--- Employee Data ---")
print(employees.head(10))

print("\n--- Department Statistics ---")
dept_stats = employees.groupby('Department').agg({
    'EmployeeID': 'count',
    'Salary': ['mean', 'min', 'max'],
    'PerformanceScore': 'mean',
    'YearsService': 'mean'
}).round(2)
dept_stats.columns = ['Count', 'AvgSalary', 'MinSalary', 'MaxSalary', 'AvgPerf', 'AvgYears']
print(dept_stats)

print("\n--- High Performers (Score >= 8) ---")
high_perf = employees[employees['PerformanceScore'] >= 8]
print(high_perf[['Name', 'Department', 'PerformanceScore', 'Salary']])

print("\n--- Salary Efficiency ---")
employees['SalaryPerPoint'] = employees['Salary'] / employees['PerformanceScore']
employees['Efficiency'] = employees['PerformanceScore'] / employees['Salary'] * 100000
print("\nMost efficient employees:")
print(employees.nlargest(5, 'Efficiency')[['Name', 'Salary', 'PerformanceScore', 'Efficiency']])

# ============================================================================
# PROJECT 5: DATA QUALITY REPORT
# ============================================================================

print("\n" + "=" * 70)
print("PROJECT 5: DATA QUALITY REPORT")
print("=" * 70)

# Create dataset with quality issues
data_quality = pd.DataFrame({
    'ID': range(1, 101),
    'Name': [f'Item_{i}' if i != 50 else None for i in range(1, 101)],  # 1 missing
    'Email': [f'item{i}@email.com' if i != 75 else 'invalid_email' for i in range(1, 101)],  # 1 invalid
    'Value': list(range(100, 200)) + [None, 999],  # 2 missing, 1 outlier
    'Category': np.random.choice(['A', 'B', 'C', 'Unknown'], 100)
})

print("\n--- Data Quality Analysis ---")
print(f"Total rows: {len(data_quality)}")
print(f"Total columns: {len(data_quality.columns)}")

print("\n--- Missing Values ---")
missing = data_quality.isnull().sum()
missing_pct = (missing / len(data_quality) * 100).round(2)
quality_report = pd.DataFrame({
    'Column': data_quality.columns,
    'Missing': missing.values,
    'Missing_%': missing_pct.values
})
print(quality_report)

print("\n--- Data Type Info ---")
for col in data_quality.columns:
    print(f"{col}: {data_quality[col].dtype}")

print("\n--- Duplicate Check ---")
duplicates = data_quality.duplicated().sum()
print(f"Duplicate rows: {duplicates}")

print("\n--- Statistical Summary ---")
print(data_quality.describe())

print("\n--- Category Distribution ---")
print(data_quality['Category'].value_counts())

# ============================================================================
# PROJECT 6: A/B TEST ANALYSIS
# ============================================================================

print("\n" + "=" * 70)
print("PROJECT 6: A/B TEST ANALYSIS")
print("=" * 70)

# Simulate A/B test data
np.random.seed(42)
ab_test = pd.DataFrame({
    'UserID': range(1, 1001),
    'Variant': np.random.choice(['Control', 'Treatment'], 1000),
    'Converted': np.random.choice([0, 1], 1000, p=[0.8, 0.2])
})

# Adjust treatment to have higher conversion
ab_test.loc[ab_test['Variant'] == 'Treatment', 'Converted'] = \
    np.random.choice([0, 1], ab_test[ab_test['Variant'] == 'Treatment'].shape[0], p=[0.7, 0.3])

print("\n--- A/B Test Results ---")
results = ab_test.groupby('Variant').agg({
    'UserID': 'count',
    'Converted': 'sum'
})
results.columns = ['Total_Users', 'Conversions']
results['ConversionRate'] = (results['Conversions'] / results['Total_Users'] * 100).round(2)
print(results)

print("\n--- Statistical Comparison ---")
control_rate = results.loc['Control', 'ConversionRate']
treatment_rate = results.loc['Treatment', 'ConversionRate']
lift = ((treatment_rate - control_rate) / control_rate * 100)
print(f"Control conversion rate: {control_rate}%")
print(f"Treatment conversion rate: {treatment_rate}%")
print(f"Lift: {lift:.2f}%")

# ============================================================================
# 7. PRACTICE RECOMMENDATIONS
# ============================================================================

print("\n" + "=" * 70)
print("7. BEST PRACTICES FOR DATA ANALYSIS")
print("=" * 70)

print("""
✓ Always explore your data first:
  - Check shape, dtypes, missing values
  - Look at head/tail and describe()
  - Identify data quality issues

✓ Clean data systematically:
  - Handle missing values appropriately
  - Fix data types
  - Remove duplicates
  - Detect and handle outliers

✓ Organize analysis:
  - Group by relevant dimensions
  - Use appropriate aggregations
  - Sort results meaningfully
  - Validate findings

✓ Document your work:
  - Add comments and section headers
  - Name variables clearly
  - Save intermediate results
  - Create summary outputs

✓ Validate results:
  - Check for data integrity
  - Verify calculations
  - Cross-reference with source
  - Test edge cases

✓ Common Pandas patterns:
  - GroupBy + Agg for summaries
  - Merge/Join for combining data
  - Filter for subsetting
  - Transform for new features
  - Apply for custom logic
""")

print("\n" + "=" * 70)
print("✓ Module 3 Example 5 Completed!")
print("=" * 70)
