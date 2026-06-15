"""
Module 2: Example 3 - Mathematical Functions and Linear Algebra
================================================================
Explore NumPy's mathematical and linear algebra capabilities.
"""

import numpy as np

print("=" * 60)
print("MODULE 2: MATHEMATICAL FUNCTIONS AND LINEAR ALGEBRA")
print("=" * 60)

# ============================================================================
# 1. BASIC MATHEMATICAL FUNCTIONS
# ============================================================================

print("\n" + "=" * 60)
print("1. BASIC MATHEMATICAL FUNCTIONS")
print("=" * 60)

arr = np.array([1, 4, 9, 16, 25])
print(f"Array: {arr}")

print(f"\nSquare root: {np.sqrt(arr)}")
print(f"Absolute value of [-1, -2, 3]: {np.abs(np.array([-1, -2, 3]))}")
print(f"Exponential (e^x): {np.exp(np.array([0, 1, 2]))}")
print(f"Natural log: {np.log(arr)}")
print(f"Log10: {np.log10(arr)}")
print(f"Power (arr^2): {np.power(arr, 2)}")

# ============================================================================
# 2. TRIGONOMETRIC FUNCTIONS
# ============================================================================

print("\n" + "=" * 60)
print("2. TRIGONOMETRIC FUNCTIONS")
print("=" * 60)

angles = np.array([0, np.pi/6, np.pi/4, np.pi/3, np.pi/2])
print("Angles (in radians):")
print(f"  0, π/6, π/4, π/3, π/2")

print(f"\nSine: {np.sin(angles).round(3)}")
print(f"Cosine: {np.cos(angles).round(3)}")
print(f"Tangent: {np.tan(angles).round(3)}")

# Inverse trigonometric functions
print(f"\nArcsin (0.5): {np.arcsin(0.5)} rad = {np.degrees(np.arcsin(0.5))}°")
print(f"Arccos (0.5): {np.arccos(0.5)} rad = {np.degrees(np.arccos(0.5))}°")
print(f"Arctan (1): {np.arctan(1)} rad = {np.degrees(np.arctan(1))}°")

# Hyperbolic functions
print(f"\nSinh(1): {np.sinh(1):.4f}")
print(f"Cosh(1): {np.cosh(1):.4f}")
print(f"Tanh(1): {np.tanh(1):.4f}")

# ============================================================================
# 3. ROUNDING FUNCTIONS
# ============================================================================

print("\n" + "=" * 60)
print("3. ROUNDING FUNCTIONS")
print("=" * 60)

arr = np.array([3.14159, 2.71828, 1.41421, 0.57721])
print(f"Original: {arr}")
print(f"Round (default decimals): {np.round(arr)}")
print(f"Round to 2 decimals: {np.round(arr, 2)}")
print(f"Ceil (round up): {np.ceil(arr)}")
print(f"Floor (round down): {np.floor(arr)}")
print(f"Truncate: {np.trunc(arr)}")

# ============================================================================
# 4. STATISTICAL FUNCTIONS
# ============================================================================

print("\n" + "=" * 60)
print("4. STATISTICAL FUNCTIONS")
print("=" * 60)

data = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
print(f"Data: {data}")

print(f"\nBasic Statistics:")
print(f"  Mean: {np.mean(data)}")
print(f"  Median: {np.median(data)}")
print(f"  Std Dev: {np.std(data):.3f}")
print(f"  Variance: {np.var(data):.3f}")

# Percentiles
print(f"\nPercentiles:")
print(f"  25th percentile (Q1): {np.percentile(data, 25)}")
print(f"  50th percentile (Q2/Median): {np.percentile(data, 50)}")
print(f"  75th percentile (Q3): {np.percentile(data, 75)}")
print(f"  90th percentile: {np.percentile(data, 90)}")

# Quantiles
print(f"\nQuantiles:")
print(f"  0.25 quantile: {np.quantile(data, 0.25)}")
print(f"  0.5 quantile: {np.quantile(data, 0.5)}")
print(f"  0.75 quantile: {np.quantile(data, 0.75)}")

# ============================================================================
# 5. LINEAR ALGEBRA - MATRIX OPERATIONS
# ============================================================================

print("\n" + "=" * 60)
print("5. LINEAR ALGEBRA - MATRIX OPERATIONS")
print("=" * 60)

# Matrix multiplication (dot product)
print("\n--- Matrix Multiplication ---")
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
print(f"Matrix A:\n{A}")
print(f"Matrix B:\n{B}")
print(f"A · B (dot product):\n{np.dot(A, B)}")
print(f"Using @ operator:\n{A @ B}")

# Vector dot product
print("\n--- Vector Dot Product ---")
v1 = np.array([1, 2, 3])
v2 = np.array([4, 5, 6])
print(f"v1: {v1}")
print(f"v2: {v2}")
print(f"v1 · v2: {np.dot(v1, v2)}")

# Cross product
print("\n--- Vector Cross Product ---")
v1 = np.array([1, 0, 0])
v2 = np.array([0, 1, 0])
print(f"v1: {v1}")
print(f"v2: {v2}")
cross = np.cross(v1, v2)
print(f"v1 × v2: {cross}")

# Transpose
print("\n--- Transpose ---")
A = np.array([[1, 2, 3], [4, 5, 6]])
print(f"Original matrix:\n{A}")
print(f"Transpose (A.T):\n{A.T}")

# ============================================================================
# 6. LINEAR ALGEBRA - ADVANCED OPERATIONS
# ============================================================================

print("\n" + "=" * 60)
print("6. LINEAR ALGEBRA - ADVANCED OPERATIONS")
print("=" * 60)

# Determinant
print("\n--- Determinant ---")
A = np.array([[1, 2], [3, 4]])
print(f"Matrix A:\n{A}")
det = np.linalg.det(A)
print(f"Determinant: {det}")

# Matrix inverse
print("\n--- Matrix Inverse ---")
print(f"Matrix A:\n{A}")
A_inv = np.linalg.inv(A)
print(f"Inverse of A:\n{A_inv.round(2)}")
print(f"A · A^(-1):\n{np.dot(A, A_inv).round(2)}")  # Should be identity

# Rank of matrix
print("\n--- Matrix Rank ---")
A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
rank = np.linalg.matrix_rank(A)
print(f"Matrix A:\n{A}")
print(f"Rank: {rank}")

# Trace (sum of diagonal)
print("\n--- Trace (Sum of Diagonal) ---")
A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
trace = np.trace(A)
print(f"Matrix A:\n{A}")
print(f"Trace: {trace}")

# Norm
print("\n--- Vector/Matrix Norms ---")
v = np.array([3, 4])
print(f"Vector: {v}")
print(f"L1 norm (|x| + |y|): {np.linalg.norm(v, ord=1)}")
print(f"L2 norm (Euclidean): {np.linalg.norm(v, ord=2):.3f}")
print(f"Frobenius norm: {np.linalg.norm(v):.3f}")

# ============================================================================
# 7. EIGENVALUES AND EIGENVECTORS
# ============================================================================

print("\n" + "=" * 60)
print("7. EIGENVALUES AND EIGENVECTORS")
print("=" * 60)

A = np.array([[4, -2], [1, 1]])
print(f"Matrix A:\n{A}")

eigenvalues, eigenvectors = np.linalg.eig(A)
print(f"\nEigenvalues: {eigenvalues.round(3)}")
print(f"Eigenvectors:\n{eigenvectors.round(3)}")

# ============================================================================
# 8. SOLVING LINEAR SYSTEMS
# ============================================================================

print("\n" + "=" * 60)
print("8. SOLVING LINEAR SYSTEMS (Ax = b)")
print("=" * 60)

# System: 2x + 3y = 8, 3x + y = 5
A = np.array([[2, 3], [3, 1]])
b = np.array([8, 5])
print(f"Matrix A:\n{A}")
print(f"Vector b: {b}")

x = np.linalg.solve(A, b)
print(f"Solution (x, y): {x.round(3)}")
print(f"Verification (Ax): {np.dot(A, x).round(3)}")

# ============================================================================
# 9. POLYNOMIAL OPERATIONS
# ============================================================================

print("\n" + "=" * 60)
print("9. POLYNOMIAL OPERATIONS")
print("=" * 60)

# Polynomial fitting
print("\n--- Polynomial Fitting ---")
x = np.array([0, 1, 2, 3, 4])
y = np.array([1, 3, 7, 13, 21])  # y = x^2 + x + 1
print(f"X: {x}")
print(f"Y: {y}")

coeffs = np.polyfit(x, y, 2)  # Fit polynomial of degree 2
print(f"Polynomial coefficients (descending): {coeffs}")
print(f"Fitted polynomial: {coeffs[0]:.2f}x^2 + {coeffs[1]:.2f}x + {coeffs[2]:.2f}")

# Evaluate polynomial
p = np.poly1d(coeffs)
y_pred = p(x)
print(f"Predicted Y: {y_pred.round(2)}")

# ============================================================================
# 10. PRACTICAL EXAMPLES
# ============================================================================

print("\n" + "=" * 60)
print("10. PRACTICAL EXAMPLES")
print("=" * 60)

# Example 1: Normalize vector
print("\n--- Example 1: Normalize Vector ---")
v = np.array([3, 4])
magnitude = np.linalg.norm(v)
normalized = v / magnitude
print(f"Original vector: {v}")
print(f"Magnitude: {magnitude}")
print(f"Normalized: {normalized.round(3)}")
print(f"Magnitude of normalized: {np.linalg.norm(normalized):.3f}")

# Example 2: Distance between points
print("\n--- Example 2: Distance Between Points ---")
p1 = np.array([0, 0])
p2 = np.array([3, 4])
distance = np.linalg.norm(p2 - p1)
print(f"Point 1: {p1}")
print(f"Point 2: {p2}")
print(f"Euclidean distance: {distance}")

# Example 3: Angle between vectors
print("\n--- Example 3: Angle Between Vectors ---")
v1 = np.array([1, 0])
v2 = np.array([1, 1])
cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
angle_rad = np.arccos(cos_angle)
angle_deg = np.degrees(angle_rad)
print(f"Vector 1: {v1}")
print(f"Vector 2: {v2}")
print(f"Angle: {angle_deg:.1f}°")

# Example 4: Correlation coefficient
print("\n--- Example 4: Correlation Coefficient ---")
x = np.array([1, 2, 3, 4, 5])
y = np.array([2, 4, 5, 4, 6])
correlation = np.corrcoef(x, y)
print(f"X: {x}")
print(f"Y: {y}")
print(f"Correlation matrix:\n{correlation}")
print(f"Correlation coefficient: {correlation[0, 1]:.3f}")

# Example 5: Covariance matrix
print("\n--- Example 5: Covariance Matrix ---")
data = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
print(f"Data:\n{data}")
cov_matrix = np.cov(data)
print(f"Covariance matrix:\n{cov_matrix}")

print("\n" + "=" * 60)
print("✓ Module 2 Example 3 Completed!")
print("=" * 60)
