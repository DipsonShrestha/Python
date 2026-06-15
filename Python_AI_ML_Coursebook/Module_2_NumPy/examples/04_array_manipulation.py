"""
Module 2: Example 4 - Array Manipulation and Reshaping
======================================================
Master advanced array manipulation techniques.
"""

import numpy as np

print("=" * 60)
print("MODULE 2: ARRAY MANIPULATION AND RESHAPING")
print("=" * 60)

# ============================================================================
# 1. RESHAPING ARRAYS
# ============================================================================

print("\n" + "=" * 60)
print("1. RESHAPING ARRAYS")
print("=" * 60)

# Basic reshape
print("\n--- Basic Reshape ---")
arr = np.arange(12)
print(f"Original array (1D): {arr}")
print(f"Shape: {arr.shape}")

reshaped = arr.reshape(3, 4)
print(f"\nReshaped to (3, 4):\n{reshaped}")
print(f"Shape: {reshaped.shape}")

reshaped = arr.reshape(2, 2, 3)
print(f"\nReshaped to (2, 2, 3):\n{reshaped}")
print(f"Shape: {reshaped.shape}")

# Flatten vs Ravel
print("\n--- Flatten vs Ravel ---")
matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print(f"Original matrix:\n{matrix}")

flattened = matrix.flatten()
print(f"\nFlattened (creates copy): {flattened}")

raveled = matrix.ravel()
print(f"Raveled (creates view): {raveled}")

# Modify ravel and see it doesn't affect original
raveled[0] = 999
print(f"After modifying ravel[0] to 999:")
print(f"  Ravel: {raveled}")
print(f"  Original: {matrix}")  # Ravel might be a view, so it could change

# ============================================================================
# 2. CONCATENATION
# ============================================================================

print("\n" + "=" * 60)
print("2. CONCATENATION")
print("=" * 60)

# Horizontal concatenation
print("\n--- Horizontal Stack (Column-wise) ---")
a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]])
print(f"Array A:\n{a}")
print(f"Array B:\n{b}")

hstack = np.hstack([a, b])
print(f"\nHStack (side by side):\n{hstack}")

# Using concatenate with axis=1
concat = np.concatenate([a, b], axis=1)
print(f"\nConcatenate (axis=1):\n{concat}")

# Vertical concatenation
print("\n--- Vertical Stack (Row-wise) ---")
vstack = np.vstack([a, b])
print(f"\nVStack (stacked vertically):\n{vstack}")

# Using concatenate with axis=0
concat = np.concatenate([a, b], axis=0)
print(f"\nConcatenate (axis=0):\n{concat}")

# Depth-wise concatenation
print("\n--- Depth Stack ---")
a = np.array([[1, 2], [3, 4]])
b = np.array([[5, 6], [7, 8]])
dstack = np.dstack([a, b])
print(f"DStack shape: {dstack.shape}")
print(f"DStack:\n{dstack}")

# ============================================================================
# 3. SPLITTING ARRAYS
# ============================================================================

print("\n" + "=" * 60)
print("3. SPLITTING ARRAYS")
print("=" * 60)

# Horizontal split
print("\n--- Horizontal Split ---")
arr = np.arange(12).reshape(3, 4)
print(f"Original array (3, 4):\n{arr}")

split = np.hsplit(arr, 2)
print(f"\nHSplit into 2 parts:")
for i, part in enumerate(split):
    print(f"Part {i+1}:\n{part}")

# Vertical split
print("\n--- Vertical Split ---")
split = np.vsplit(arr, 3)
print(f"\nVSplit into 3 parts:")
for i, part in enumerate(split):
    print(f"Part {i+1}: {part}")

# Using split with indices
print("\n--- Split at Indices ---")
arr = np.arange(10)
print(f"Original array: {arr}")
split = np.split(arr, [3, 7])
print(f"Split at indices [3, 7]:")
for i, part in enumerate(split):
    print(f"  Part {i+1}: {part}")

# ============================================================================
# 4. REPEATING AND TILING
# ============================================================================

print("\n" + "=" * 60)
print("4. REPEATING AND TILING")
print("=" * 60)

# Repeat elements
print("\n--- Repeat Elements ---")
arr = np.array([1, 2, 3])
print(f"Original array: {arr}")
print(f"Repeat each element 3 times: {np.repeat(arr, 3)}")

# Repeat array
print(f"Repeat array 2 times: {np.repeat(arr, 2)}")

# Tile array
print("\n--- Tile Array ---")
print(f"Original array: {arr}")
print(f"Tile 2 times: {np.tile(arr, 2)}")
print(f"Tile (2, 3):\n{np.tile(arr, (2, 3))}")

# 2D repeat
print("\n--- 2D Repeat ---")
matrix = np.array([[1, 2], [3, 4]])
print(f"Original:\n{matrix}")
print(f"Repeat along axis 0:\n{np.repeat(matrix, 2, axis=0)}")
print(f"Repeat along axis 1:\n{np.repeat(matrix, 2, axis=1)}")

# ============================================================================
# 5. STACKING AND UNSTACKING
# ============================================================================

print("\n" + "=" * 60)
print("5. STACKING AND UNSTACKING")
print("=" * 60)

# Stack operations
print("\n--- Stack Operations ---")
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])
print(f"Array A: {a}")
print(f"Array B: {b}")

stacked = np.stack([a, b])
print(f"Stack: {stacked.shape}")
print(f"Stacked:\n{stacked}")

stacked_cols = np.stack([a, b], axis=1)
print(f"\nStack (axis=1):\n{stacked_cols}")

# ============================================================================
# 6. FANCY INDEXING
# ============================================================================

print("\n" + "=" * 60)
print("6. FANCY INDEXING")
print("=" * 60)

# Integer array indexing
print("\n--- Integer Array Indexing ---")
arr = np.array([10, 20, 30, 40, 50])
indices = np.array([0, 2, 4, 1])
print(f"Array: {arr}")
print(f"Indices: {indices}")
print(f"Selected: {arr[indices]}")

# 2D fancy indexing
print("\n--- 2D Fancy Indexing ---")
matrix = np.arange(12).reshape(3, 4)
print(f"Matrix:\n{matrix}")

row_indices = np.array([0, 1, 2])
col_indices = np.array([0, 1, 2])
print(f"\nElements at (0,0), (1,1), (2,2): {matrix[row_indices, col_indices]}")

# Boolean indexing
print("\n--- Boolean Indexing ---")
arr = np.array([1, 5, 3, 9, 2, 8, 4, 7])
mask = arr > 5
print(f"Array: {arr}")
print(f"Mask (arr > 5): {mask}")
print(f"Selected: {arr[mask]}")

# ============================================================================
# 7. ADVANCED SLICING
# ============================================================================

print("\n" + "=" * 60)
print("7. ADVANCED SLICING")
print("=" * 60)

# Multi-dimensional slicing
print("\n--- Multi-dimensional Slicing ---")
arr = np.arange(24).reshape(2, 3, 4)
print(f"Array shape: {arr.shape}")
print(f"Array:\n{arr}")

print(f"\narr[0, :, :] (first 2D array):\n{arr[0, :, :]}")
print(f"\narr[:, 0, :] (all first row):\n{arr[:, 0, :]}")
print(f"\narr[:, :, 0] (all first column):\n{arr[:, :, 0]}")

# Strided slicing
print("\n--- Strided Slicing ---")
arr = np.arange(10)
print(f"Array: {arr}")
print(f"Every 2nd element: {arr[::2]}")
print(f"Every 3rd element: {arr[::3]}")
print(f"Reverse: {arr[::-1]}")
print(f"Every 2nd element (reversed): {arr[::-2]}")

# ============================================================================
# 8. ADDING AND REMOVING DIMENSIONS
# ============================================================================

print("\n" + "=" * 60)
print("8. ADDING AND REMOVING DIMENSIONS")
print("=" * 60)

# Add dimension with newaxis
print("\n--- Add Dimension with newaxis ---")
arr = np.array([1, 2, 3])
print(f"Original shape: {arr.shape}")
print(f"Array: {arr}")

arr_col = arr[:, np.newaxis]
print(f"\nColumn shape: {arr_col.shape}")
print(f"Column:\n{arr_col}")

arr_row = arr[np.newaxis, :]
print(f"\nRow shape: {arr_row.shape}")
print(f"Row:\n{arr_row}")

# Expand dims
print("\n--- Expand Dims ---")
arr = np.array([1, 2, 3])
expanded = np.expand_dims(arr, axis=0)
print(f"Expand dims (axis=0): shape {expanded.shape}")
print(f"Result:\n{expanded}")

expanded = np.expand_dims(arr, axis=1)
print(f"\nExpand dims (axis=1): shape {expanded.shape}")
print(f"Result:\n{expanded}")

# Squeeze (remove single dimensions)
print("\n--- Squeeze ---")
arr = np.array([[[1, 2, 3]]])
print(f"Original shape: {arr.shape}")
squeezed = np.squeeze(arr)
print(f"Squeezed: {squeezed.shape}")
print(f"Result: {squeezed}")

# ============================================================================
# 9. ROTATION AND FLIPPING
# ============================================================================

print("\n" + "=" * 60)
print("9. ROTATION AND FLIPPING")
print("=" * 60)

print("\n--- Rotation ---")
matrix = np.arange(9).reshape(3, 3)
print(f"Original:\n{matrix}")
print(f"\nRotate 90° (k=1): \n{np.rot90(matrix, k=1)}")
print(f"\nRotate 180° (k=2): \n{np.rot90(matrix, k=2)}")
print(f"\nRotate 270° (k=3): \n{np.rot90(matrix, k=3)}")

print("\n--- Flipping ---")
matrix = np.arange(9).reshape(3, 3)
print(f"Original:\n{matrix}")
print(f"\nFlip left-right:\n{np.fliplr(matrix)}")
print(f"\nFlip up-down:\n{np.flipud(matrix)}")

# ============================================================================
# 10. PRACTICAL EXAMPLES
# ============================================================================

print("\n" + "=" * 60)
print("10. PRACTICAL EXAMPLES")
print("=" * 60)

# Example 1: Batch processing
print("\n--- Example 1: Batch Processing ---")
images = np.random.randint(0, 256, (3, 28, 28))
print(f"3 images of shape (28, 28): {images.shape}")
flattened = images.reshape(3, -1)
print(f"Flattened for ML: {flattened.shape}")

# Example 2: Time series reshaping
print("\n--- Example 2: Time Series to Sequences ---")
series = np.arange(10)
window_size = 3
sequences = []
for i in range(len(series) - window_size + 1):
    sequences.append(series[i:i + window_size])
sequences = np.array(sequences)
print(f"Time series: {series}")
print(f"Sequences (window=3):\n{sequences}")

# Example 3: Matrix transpose for computation
print("\n--- Example 3: Matrix Operations ---")
X = np.array([[1, 2], [3, 4], [5, 6]])
print(f"Feature matrix X (3x2):\n{X}")
XTX = X.T @ X
print(f"X^T X:\n{XTX}")

# Example 4: Batch normalization
print("\n--- Example 4: Normalization ---")
data = np.array([10, 20, 30, 40, 50])
print(f"Original data: {data}")
normalized = (data - data.mean()) / data.std()
print(f"Normalized: {normalized.round(2)}")

# Example 5: One-hot encoding simulation
print("\n--- Example 5: One-Hot Encoding ---")
labels = np.array([0, 1, 2, 1, 0])
num_classes = 3
one_hot = np.zeros((len(labels), num_classes))
one_hot[np.arange(len(labels)), labels] = 1
print(f"Labels: {labels}")
print(f"One-hot encoded:\n{one_hot.astype(int)}")

print("\n" + "=" * 60)
print("✓ Module 2 Example 4 Completed!")
print("=" * 60)
