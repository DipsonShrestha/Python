"""
Module 2: Example 1 - NumPy Array Basics
==========================================
Comprehensive introduction to NumPy arrays, creation methods, and properties.
"""

import numpy as np

print("=" * 60)
print("MODULE 2: NUMPY ARRAY BASICS - COMPLETE TUTORIAL")
print("=" * 60)

# ============================================================================
# 1. WHAT IS NUMPY?
# ============================================================================

print("\n" + "=" * 60)
print("1. WHY USE NUMPY?")
print("=" * 60)

# Python list vs NumPy array speed comparison
print("\nPython List:")
python_list = [1, 2, 3, 4, 5]
print(f"  Data: {python_list}")
print(f"  Type: {type(python_list)}")

print("\nNumPy Array:")
numpy_array = np.array([1, 2, 3, 4, 5])
print(f"  Data: {numpy_array}")
print(f"  Type: {type(numpy_array)}")

print("\nAdvantages of NumPy:")
print("  ✓ 50-100x faster than Python lists")
print("  ✓ Less memory usage")
print("  ✓ Convenient mathematical operations")
print("  ✓ Broadcasting for elegant operations")
print("  ✓ Foundation for Pandas, SciPy, scikit-learn")

# ============================================================================
# 2. CREATING ARRAYS
# ============================================================================

print("\n" + "=" * 60)
print("2. CREATING ARRAYS")
print("=" * 60)

# Method 1: From Python list
print("\n--- From Python List ---")
arr_from_list = np.array([1, 2, 3, 4, 5])
print(f"np.array([1, 2, 3, 4, 5]): {arr_from_list}")

# Method 2: From nested list (2D)
print("\n--- 2D Array (from nested list) ---")
arr_2d = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print("np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]]):")
print(arr_2d)

# Method 3: Using np.zeros()
print("\n--- Array of Zeros ---")
zeros_1d = np.zeros(5)
print(f"np.zeros(5): {zeros_1d}")
zeros_2d = np.zeros((3, 4))
print(f"np.zeros((3, 4)):\n{zeros_2d}")

# Method 4: Using np.ones()
print("\n--- Array of Ones ---")
ones_1d = np.ones(5)
print(f"np.ones(5): {ones_1d}")
ones_2d = np.ones((2, 3))
print(f"np.ones((2, 3)):\n{ones_2d}")

# Method 5: Using np.arange() - like range() but returns array
print("\n--- Using arange() ---")
range_arr = np.arange(0, 10, 2)
print(f"np.arange(0, 10, 2): {range_arr}")

# Method 6: Using np.linspace() - evenly spaced numbers
print("\n--- Using linspace() ---")
linspace_arr = np.linspace(0, 1, 5)
print(f"np.linspace(0, 1, 5): {linspace_arr}")

# Method 7: Identity matrix
print("\n--- Identity Matrix ---")
identity = np.eye(3)
print("np.eye(3):")
print(identity)

# Method 8: Random arrays
print("\n--- Random Arrays ---")
random_uniform = np.random.random(5)
print(f"np.random.random(5): {random_uniform}")

random_normal = np.random.randn(3)
print(f"np.random.randn(3): {random_normal}")

# Method 9: Full (fill with specific value)
print("\n--- Array filled with specific value ---")
full_arr = np.full(5, 7)
print(f"np.full(5, 7): {full_arr}")

# ============================================================================
# 3. ARRAY PROPERTIES AND ATTRIBUTES
# ============================================================================

print("\n" + "=" * 60)
print("3. ARRAY PROPERTIES AND ATTRIBUTES")
print("=" * 60)

# 1D Array Properties
print("\n--- 1D Array Properties ---")
arr_1d = np.array([10, 20, 30, 40, 50])
print(f"Array: {arr_1d}")
print(f"Shape: {arr_1d.shape}")           # (5,)
print(f"Size: {arr_1d.size}")             # 5
print(f"Dimension (ndim): {arr_1d.ndim}") # 1
print(f"Data type: {arr_1d.dtype}")       # int64
print(f"Item size (bytes): {arr_1d.itemsize}")

# 2D Array Properties
print("\n--- 2D Array Properties ---")
arr_2d = np.array([[1, 2, 3], [4, 5, 6]])
print(f"Array:\n{arr_2d}")
print(f"Shape: {arr_2d.shape}")           # (2, 3)
print(f"Size: {arr_2d.size}")             # 6
print(f"Dimension (ndim): {arr_2d.ndim}") # 2

# 3D Array
print("\n--- 3D Array ---")
arr_3d = np.array([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
print(f"Shape: {arr_3d.shape}")           # (2, 2, 2)
print(f"Size: {arr_3d.size}")             # 8
print(f"Dimension: {arr_3d.ndim}")        # 3

# ============================================================================
# 4. DATA TYPES (DTYPE)
# ============================================================================

print("\n" + "=" * 60)
print("4. DATA TYPES IN NUMPY")
print("=" * 60)

print("\n--- Integer Types ---")
int8_arr = np.array([1, 2, 3], dtype=np.int8)
int32_arr = np.array([1, 2, 3], dtype=np.int32)
int64_arr = np.array([1, 2, 3], dtype=np.int64)
print(f"int8: {int8_arr} (dtype: {int8_arr.dtype})")
print(f"int32: {int32_arr} (dtype: {int32_arr.dtype})")
print(f"int64: {int64_arr} (dtype: {int64_arr.dtype})")

print("\n--- Float Types ---")
float32_arr = np.array([1.5, 2.5, 3.5], dtype=np.float32)
float64_arr = np.array([1.5, 2.5, 3.5], dtype=np.float64)
print(f"float32: {float32_arr} (dtype: {float32_arr.dtype})")
print(f"float64: {float64_arr} (dtype: {float64_arr.dtype})")

print("\n--- Other Types ---")
bool_arr = np.array([True, False, True], dtype=bool)
complex_arr = np.array([1+2j, 3+4j], dtype=complex)
print(f"Boolean: {bool_arr} (dtype: {bool_arr.dtype})")
print(f"Complex: {complex_arr} (dtype: {complex_arr.dtype})")

# Type Conversion
print("\n--- Type Conversion (astype) ---")
original = np.array([1, 2, 3], dtype=np.int32)
print(f"Original: {original} (dtype: {original.dtype})")
converted = original.astype(np.float64)
print(f"Converted to float64: {converted} (dtype: {converted.dtype})")
converted_to_str = original.astype(str)
print(f"Converted to string: {converted_to_str} (dtype: {converted_to_str.dtype})")

# ============================================================================
# 5. INDEXING AND SLICING
# ============================================================================

print("\n" + "=" * 60)
print("5. INDEXING AND SLICING")
print("=" * 60)

# 1D Indexing
print("\n--- 1D Array Indexing ---")
arr = np.array([10, 20, 30, 40, 50])
print(f"Array: {arr}")
print(f"arr[0]: {arr[0]}")          # First element
print(f"arr[2]: {arr[2]}")          # Third element
print(f"arr[-1]: {arr[-1]}")        # Last element
print(f"arr[-2]: {arr[-2]}")        # Second to last

# 1D Slicing [start:stop:step]
print("\n--- 1D Array Slicing ---")
print(f"arr[1:4]: {arr[1:4]}")      # Index 1 to 3
print(f"arr[::2]: {arr[::2]}")      # Every 2nd element
print(f"arr[::-1]: {arr[::-1]}")    # Reversed
print(f"arr[1:]: {arr[1:]}")        # From index 1 to end
print(f"arr[:3]: {arr[:3]}")        # From start to index 2

# 2D Indexing
print("\n--- 2D Array Indexing ---")
arr_2d = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print(f"Array:\n{arr_2d}")
print(f"arr_2d[0, 0]: {arr_2d[0, 0]}")      # Element at (0,0)
print(f"arr_2d[1, 2]: {arr_2d[1, 2]}")      # Element at (1,2)
print(f"arr_2d[2, 1]: {arr_2d[2, 1]}")      # Element at (2,1)

# 2D Slicing
print("\n--- 2D Array Slicing ---")
print(f"arr_2d[0, :]: {arr_2d[0, :]}")      # First row
print(f"arr_2d[:, 0]: {arr_2d[:, 0]}")      # First column
print(f"arr_2d[1:, 1:]: \n{arr_2d[1:, 1:]}")  # Bottom-right 2x2
print(f"arr_2d[0:2, 0:2]: \n{arr_2d[0:2, 0:2]}")  # Top-left 2x2

# ============================================================================
# 6. BASIC ARRAY OPERATIONS
# ============================================================================

print("\n" + "=" * 60)
print("6. BASIC ARRAY OPERATIONS")
print("=" * 60)

# Element-wise operations
print("\n--- Element-wise Operations ---")
a = np.array([1, 2, 3, 4])
b = np.array([10, 20, 30, 40])

print(f"a = {a}")
print(f"b = {b}")
print(f"a + b = {a + b}")
print(f"a - b = {a - b}")
print(f"a * b = {a * b}")
print(f"b / a = {b / a}")
print(f"a ** 2 = {a ** 2}")

# Scalar operations
print("\n--- Scalar Operations ---")
arr = np.array([1, 2, 3, 4, 5])
print(f"Array: {arr}")
print(f"Array + 10: {arr + 10}")
print(f"Array * 2: {arr * 2}")
print(f"Array / 2: {arr / 2}")
print(f"10 - Array: {10 - arr}")

# ============================================================================
# 7. STATISTICAL FUNCTIONS
# ============================================================================

print("\n" + "=" * 60)
print("7. STATISTICAL FUNCTIONS")
print("=" * 60)

arr = np.array([3, 1, 4, 1, 5, 9, 2, 6, 5, 3])
print(f"Array: {arr}")
print(f"Sum: {arr.sum()}")
print(f"Mean: {arr.mean():.2f}")
print(f"Median: {np.median(arr):.2f}")
print(f"Min: {arr.min()}")
print(f"Max: {arr.max()}")
print(f"Standard Deviation: {arr.std():.2f}")
print(f"Variance: {arr.var():.2f}")

# For 2D arrays with axis
print("\n--- Statistics with Axis (2D Array) ---")
arr_2d = np.array([[1, 2, 3], [4, 5, 6]])
print(f"Array:\n{arr_2d}")
print(f"Sum of entire array: {arr_2d.sum()}")
print(f"Sum along axis 0 (columns): {arr_2d.sum(axis=0)}")
print(f"Sum along axis 1 (rows): {arr_2d.sum(axis=1)}")
print(f"Mean along axis 0: {arr_2d.mean(axis=0)}")
print(f"Mean along axis 1: {arr_2d.mean(axis=1)}")

# ============================================================================
# 8. FINDING ELEMENTS
# ============================================================================

print("\n" + "=" * 60)
print("8. FINDING ELEMENTS AND LOGICAL OPERATIONS")
print("=" * 60)

arr = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
print(f"Array: {arr}")

# Find maximum and minimum
print(f"\nMax value: {arr.max()}")
print(f"Max index: {arr.argmax()}")
print(f"Min value: {arr.min()}")
print(f"Min index: {arr.argmin()}")

# Where certain conditions are true
print("\n--- Conditional Operations ---")
print(f"arr > 5: {arr > 5}")
print(f"Elements > 5: {arr[arr > 5]}")
print(f"arr < 3: {arr < 3}")
print(f"Elements < 3: {arr[arr < 3]}")

# Count elements matching condition
print(f"Count of elements > 5: {(arr > 5).sum()}")
print(f"Count of elements == 5: {(arr == 5).sum()}")

# ============================================================================
# 9. ARRAY COPYING AND VIEWS
# ============================================================================

print("\n" + "=" * 60)
print("9. ARRAY COPYING AND VIEWS")
print("=" * 60)

original = np.array([1, 2, 3, 4, 5])
print(f"Original array: {original}")

# Creating a view (reference)
view = original[1:4]
print(f"\nView (original[1:4]): {view}")
view[0] = 100
print(f"After modifying view[0] = 100:")
print(f"  View: {view}")
print(f"  Original: {original}")  # Original is also modified!

# Creating a copy (independent)
original2 = np.array([1, 2, 3, 4, 5])
copy = original2.copy()
copy[0] = 999
print(f"\nUsing copy():")
print(f"  Copy: {copy}")
print(f"  Original: {original2}")  # Original is not affected

# ============================================================================
# 10. PRACTICAL EXAMPLES
# ============================================================================

print("\n" + "=" * 60)
print("10. PRACTICAL EXAMPLES")
print("=" * 60)

# Example 1: Student Grades
print("\n--- Example 1: Student Grades ---")
grades = np.array([85, 92, 78, 95, 88, 76, 91, 89])
print(f"Grades: {grades}")
print(f"Average: {grades.mean():.1f}")
print(f"Highest: {grades.max()}")
print(f"Lowest: {grades.min()}")
print(f"Students with grade > 90: {(grades > 90).sum()}")
print(f"Passing students (>= 70): {(grades >= 70).sum()}")

# Example 2: Temperature Data
print("\n--- Example 2: Temperature Data ---")
temperatures = np.array([68, 72, 75, 73, 70, 71, 69, 74])
print(f"Daily temps (°F): {temperatures}")
temp_celsius = (temperatures - 32) * 5/9
print(f"In Celsius: {temp_celsius.round(1)}")
print(f"Average: {temp_celsius.mean():.1f}°C")

# Example 3: Matrix Operations
print("\n--- Example 3: Matrix Operations ---")
matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print(f"Matrix:\n{matrix}")
print(f"Diagonal elements: {np.diag(matrix)}")
print(f"Transpose:\n{matrix.T}")

print("\n" + "=" * 60)
print("✓ Module 2 Example 1 Completed!")
print("=" * 60)\n