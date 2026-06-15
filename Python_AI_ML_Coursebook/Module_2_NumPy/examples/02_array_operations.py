"""
Module 2: Example 2 - Array Operations and Broadcasting
========================================================
Master element-wise operations, broadcasting, and array aggregation.
"""

import numpy as np

print("=" * 60)
print("MODULE 2: ARRAY OPERATIONS AND BROADCASTING")
print("=" * 60)

# ============================================================================
# 1. ELEMENT-WISE OPERATIONS
# ============================================================================

print("\n" + "=" * 60)
print("1. ELEMENT-WISE OPERATIONS")
print("=" * 60)

# Basic arithmetic operations
print("\n--- Basic Arithmetic ---")
a = np.array([1, 2, 3, 4, 5])
b = np.array([10, 20, 30, 40, 50])

print(f"a = {a}")
print(f"b = {b}")
print(f"\nAddition:      a + b = {a + b}")
print(f"Subtraction:   a - b = {a - b}")
print(f"Multiplication: a * b = {a * b}")
print(f"Division:      b / a = {b / a}")
print(f"Floor Division: b // a = {b // a}")
print(f"Modulus:       b % a = {b % a}")
print(f"Exponentiation: a ** 2 = {a ** 2}")

# Comparison operations
print("\n--- Comparison Operations ---")
arr = np.array([1, 5, 3, 9, 2])
print(f"Array: {arr}")
print(f"arr > 3: {arr > 3}")
print(f"arr < 5: {arr < 5}")
print(f"arr == 5: {arr == 5}")
print(f"arr >= 3: {arr >= 3}")

# Logical operations
print("\n--- Logical Operations ---")
a = np.array([True, True, False, False])
b = np.array([True, False, True, False])
print(f"a = {a}")
print(f"b = {b}")
print(f"a & b (AND): {a & b}")
print(f"a | b (OR): {a | b}")
print(f"~a (NOT): {~a}")
print(f"a ^ b (XOR): {a ^ b}")

# ============================================================================
# 2. SCALAR OPERATIONS
# ============================================================================

print("\n" + "=" * 60)
print("2. SCALAR OPERATIONS")
print("=" * 60)

arr = np.array([1, 2, 3, 4, 5])
print(f"Original array: {arr}")
print(f"arr + 10: {arr + 10}")
print(f"arr - 2: {arr - 2}")
print(f"arr * 3: {arr * 3}")
print(f"arr / 2: {arr / 2}")
print(f"arr ** 2: {arr ** 2}")
print(f"100 - arr: {100 - arr}")

# ============================================================================
# 3. BROADCASTING
# ============================================================================

print("\n" + "=" * 60)
print("3. BROADCASTING - A POWERFUL NUMPY FEATURE")
print("=" * 60)

# Broadcasting Rule:
# When operating on two arrays, NumPy compares their shapes element-wise.
# It starts with the trailing dimensions and works its way forward.
# Two dimensions are compatible when they are equal or one of them is 1.

print("\n--- Example 1: 1D Array + Scalar ---")
arr = np.array([1, 2, 3, 4, 5])
scalar = 10
result = arr + scalar
print(f"Array shape: {arr.shape}, Scalar shape: ()")
print(f"Array: {arr}")
print(f"Scalar: {scalar}")
print(f"Result: {result}")

print("\n--- Example 2: 2D Array + 1D Array (Row) ---")
matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
row = np.array([10, 20, 30])
print(f"Matrix shape: {matrix.shape}")
print(f"Matrix:\n{matrix}")
print(f"Row shape: {row.shape}")
print(f"Row: {row}")
result = matrix + row
print(f"Result (matrix + row):\n{result}")

print("\n--- Example 3: 2D Array + 1D Array (Column) ---")
matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
column = np.array([[10], [20], [30]])
print(f"Matrix shape: {matrix.shape}")
print(f"Matrix:\n{matrix}")
print(f"Column shape: {column.shape}")
print(f"Column:\n{column}")
result = matrix + column
print(f"Result (matrix + column):\n{result}")

print("\n--- Example 4: Matrix * Vector (Element-wise) ---")
matrix = np.array([[1, 2, 3], [4, 5, 6]])
vector = np.array([2, 2, 2])
print(f"Matrix shape: {matrix.shape}")
print(f"Matrix:\n{matrix}")
print(f"Vector shape: {vector.shape}")
print(f"Vector: {vector}")
result = matrix * vector
print(f"Result (matrix * vector):\n{result}")

print("\n--- Example 5: 3D Broadcasting ---")
array_3d = np.arange(24).reshape(2, 3, 4)
vector = np.array([1, 2, 3, 4])
print(f"3D Array shape: {array_3d.shape}")
print(f"Vector shape: {vector.shape}")
result = array_3d + vector
print(f"Result shape: {result.shape}")
print(f"Result:\n{result}")

# ============================================================================
# 4. COMPARISON AND FILTERING
# ============================================================================

print("\n" + "=" * 60)
print("4. COMPARISON AND FILTERING")
print("=" * 60)

arr = np.array([10, 25, 30, 15, 40, 5, 35])
print(f"Array: {arr}")

# Boolean indexing
print("\n--- Boolean Indexing ---")
mask = arr > 20
print(f"arr > 20: {mask}")
print(f"Elements > 20: {arr[mask]}")

print(f"\nElements < 15: {arr[arr < 15]}")
print(f"Even numbers: {arr[arr % 2 == 0]}")
print(f"Multiples of 5: {arr[arr % 5 == 0]}")

# Using np.where()
print("\n--- Using np.where() ---")
arr = np.array([1, 2, 3, 4, 5])
result = np.where(arr > 3, arr * 2, arr)  # If > 3, multiply by 2, else keep as is
print(f"Array: {arr}")
print(f"Where arr > 3: multiply by 2, else keep: {result}")

# ============================================================================
# 5. AGGREGATION FUNCTIONS
# ============================================================================

print("\n" + "=" * 60)
print("5. AGGREGATION FUNCTIONS")
print("=" * 60)

print("\n--- 1D Array Aggregation ---")
arr = np.array([3, 1, 4, 1, 5, 9, 2, 6])
print(f"Array: {arr}")
print(f"Sum: {arr.sum()}")
print(f"Mean: {arr.mean()}")
print(f"Median: {np.median(arr)}")
print(f"Min: {arr.min()}")
print(f"Max: {arr.max()}")
print(f"Std Dev: {arr.std()}")
print(f"Variance: {arr.var()}")
print(f"Product: {arr.prod()}")

print("\n--- 2D Array Aggregation (with axis) ---")
matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print(f"Matrix:\n{matrix}")

print(f"\nSum of all: {matrix.sum()}")
print(f"Sum along axis 0 (sum columns): {matrix.sum(axis=0)}")
print(f"Sum along axis 1 (sum rows): {matrix.sum(axis=1)}")

print(f"\nMean of all: {matrix.mean()}")
print(f"Mean along axis 0: {matrix.mean(axis=0)}")
print(f"Mean along axis 1: {matrix.mean(axis=1)}")

print(f"\nMin of all: {matrix.min()}")
print(f"Min along axis 0: {matrix.min(axis=0)}")
print(f"Min along axis 1: {matrix.min(axis=1)}")

# Cumulative operations
print("\n--- Cumulative Operations ---")
arr = np.array([1, 2, 3, 4, 5])
print(f"Array: {arr}")
print(f"Cumulative sum: {np.cumsum(arr)}")
print(f"Cumulative product: {np.cumprod(arr)}")

# ============================================================================
# 6. SORTING AND SEARCHING
# ============================================================================

print("\n" + "=" * 60)
print("6. SORTING AND SEARCHING")
print("=" * 60)

arr = np.array([3, 1, 4, 1, 5, 9, 2, 6])
print(f"Array: {arr}")

print(f"\nSorted array: {np.sort(arr)}")
print(f"Sorted descending: {np.sort(arr)[::-1]}")
print(f"Indices that would sort: {np.argsort(arr)}")

# Finding max/min and their indices
print(f"\nMax value: {arr.max()}, Index: {arr.argmax()}")
print(f"Min value: {arr.min()}, Index: {arr.argmin()}")

# Using np.where() to find indices
print(f"\nIndices where arr > 4: {np.where(arr > 4)[0]}")
print(f"Elements where arr > 4: {arr[arr > 4]}")

# ============================================================================
# 7. SET OPERATIONS
# ============================================================================

print("\n" + "=" * 60)
print("7. SET OPERATIONS")
print("=" * 60)

arr1 = np.array([1, 2, 3, 4, 5])
arr2 = np.array([3, 4, 5, 6, 7])

print(f"Array 1: {arr1}")
print(f"Array 2: {arr2}")

print(f"\nUnion (unique elements from both): {np.union1d(arr1, arr2)}")
print(f"Intersection (common elements): {np.intersect1d(arr1, arr2)}")
print(f"Difference (in arr1 but not arr2): {np.setdiff1d(arr1, arr2)}")
print(f"XOR (in arr1 or arr2 but not both): {np.setxor1d(arr1, arr2)}")

# ============================================================================
# 8. PRACTICAL EXAMPLES
# ============================================================================

print("\n" + "=" * 60)
print("8. PRACTICAL EXAMPLES")
print("=" * 60)

# Example 1: Grade normalization
print("\n--- Example 1: Grade Scaling ---")
grades = np.array([85, 92, 78, 95, 88, 76, 91, 89])
print(f"Original grades: {grades}")
min_grade = grades.min()
max_grade = grades.max()
normalized = (grades - min_grade) / (max_grade - min_grade)
print(f"Normalized (0-1): {normalized.round(2)}")

# Example 2: Temperature analysis
print("\n--- Example 2: Temperature Analysis ---")
temps_f = np.array([68, 72, 75, 73, 70, 71, 69, 74])
temps_c = (temps_f - 32) * 5/9
print(f"Temperatures (°F): {temps_f}")
print(f"Temperatures (°C): {temps_c.round(1)}")
print(f"Average: {temps_c.mean():.1f}°C")
print(f"Days above 22°C: {(temps_c > 22).sum()}")

# Example 3: Sales analysis
print("\n--- Example 3: Sales Analysis ---")
sales = np.array([100, 150, 120, 200, 180, 90, 210])
threshold = sales.mean()
above_avg = sales[sales > threshold]
print(f"Sales: {sales}")
print(f"Average: {threshold:.0f}")
print(f"Above average sales: {above_avg}")
print(f"Percentage above average: {(sales > threshold).sum() / len(sales) * 100:.1f}%")

# Example 4: Matrix operations
print("\n--- Example 4: Matrix Scaling ---")
matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print(f"Original matrix:\n{matrix}")
scaled = matrix * 10
print(f"Scaled by 10:\n{scaled}")

print("\n" + "=" * 60)
print("✓ Module 2 Example 2 Completed!")
print("=" * 60)
