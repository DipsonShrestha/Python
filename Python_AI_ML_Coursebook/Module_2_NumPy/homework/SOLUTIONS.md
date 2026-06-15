# Module 2: NumPy - Homework Solutions

## Solution Set 1: Array Creation and Basics

### Problem 1.1: Create a 5x5 array with random values
**Solution:**
```python
import numpy as np

# Create 5x5 random array
arr = np.random.rand(5, 5)
print(arr)
```

### Problem 1.2: Create an array with values from 1 to 50, reshape to 5x10
**Solution:**
```python
arr = np.arange(1, 51).reshape(5, 10)
print(arr)
print(f"Shape: {arr.shape}")
```

### Problem 1.3: Create a 3x3 array with all zeros, then set diagonal to 1
**Solution:**
```python
arr = np.zeros((3, 3))
np.fill_diagonal(arr, 1)
print(arr)
# Alternative: arr = np.eye(3)
```

### Problem 1.4: Create array [1, 2, 3, 4, 5] and change dtype to float
**Solution:**
```python
arr = np.array([1, 2, 3, 4, 5], dtype=float)
print(arr)
print(arr.dtype)

# Or convert existing array
arr = np.array([1, 2, 3, 4, 5])
arr = arr.astype(float)
```

### Problem 1.5: Create 100 equally spaced values between 0 and 10
**Solution:**
```python
arr = np.linspace(0, 10, 100)
print(arr)
print(f"Length: {len(arr)}")
```

---

## Solution Set 2: Array Operations

### Problem 2.1: Element-wise operations on [1,2,3,4,5]
**Solution:**
```python
a = np.array([1, 2, 3, 4, 5])
b = np.array([10, 20, 30, 40, 50])

print(f"Add: {a + b}")
print(f"Multiply: {a * b}")
print(f"Divide: {b / a}")
print(f"Power: {a ** 2}")
```

### Problem 2.2: Broadcasting - add vector to each row of matrix
**Solution:**
```python
matrix = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
vector = np.array([10, 20, 30])

result = matrix + vector
print(result)
# Each row gets the vector added due to broadcasting
```

### Problem 2.3: Extract values > 5 from [2, 8, 3, 9, 1, 7, 4, 6]
**Solution:**
```python
arr = np.array([2, 8, 3, 9, 1, 7, 4, 6])
filtered = arr[arr > 5]
print(filtered)
# Output: [8 9 7 6]
```

### Problem 2.4: Replace all values < 5 with 0
**Solution:**
```python
arr = np.array([2, 8, 3, 9, 1, 7, 4, 6])
arr[arr < 5] = 0
print(arr)

# Alternative using np.where
arr = np.array([2, 8, 3, 9, 1, 7, 4, 6])
arr = np.where(arr < 5, 0, arr)
```

### Problem 2.5: Calculate mean and std of each column in 3x4 matrix
**Solution:**
```python
matrix = np.random.rand(3, 4)
col_means = matrix.mean(axis=0)
col_stds = matrix.std(axis=0)

print(f"Column means: {col_means}")
print(f"Column stds: {col_stds}")
```

---

## Solution Set 3: Indexing and Slicing

### Problem 3.1: Get first 3 rows of 5x5 array
**Solution:**
```python
arr = np.arange(25).reshape(5, 5)
first_3 = arr[:3, :]
print(first_3)
```

### Problem 3.2: Get last 2 columns of matrix
**Solution:**
```python
arr = np.arange(25).reshape(5, 5)
last_2_cols = arr[:, -2:]
print(last_2_cols)
```

### Problem 3.3: Get every other element from [0, 1, ..., 19]
**Solution:**
```python
arr = np.arange(20)
every_other = arr[::2]
print(every_other)
# Output: [0, 2, 4, 6, ..., 18]
```

### Problem 3.4: Reverse an array
**Solution:**
```python
arr = np.array([1, 2, 3, 4, 5])
reversed_arr = arr[::-1]
print(reversed_arr)
# Output: [5, 4, 3, 2, 1]
```

### Problem 3.5: Extract diagonal elements from 4x4 array
**Solution:**
```python
arr = np.arange(16).reshape(4, 4)
diagonal = np.diag(arr)
print(diagonal)
```

---

## Solution Set 4: Mathematical Functions

### Problem 4.1: Calculate sqrt, sin, cos of array values
**Solution:**
```python
arr = np.array([1, 4, 9, 16, 25])
print(f"Square roots: {np.sqrt(arr)}")

angles = np.array([0, np.pi/4, np.pi/2])
print(f"Sin: {np.sin(angles)}")
print(f"Cos: {np.cos(angles)}")
```

### Problem 4.2: Find min, max, mean of [[1,2,3], [4,5,6]]
**Solution:**
```python
matrix = np.array([[1, 2, 3], [4, 5, 6]])
print(f"Min: {matrix.min()}")
print(f"Max: {matrix.max()}")
print(f"Mean: {matrix.mean()}")

# By axis
print(f"Row mins: {matrix.min(axis=1)}")
print(f"Col maxes: {matrix.max(axis=0)}")
```

### Problem 4.3: Calculate sum along axis 0 and axis 1
**Solution:**
```python
matrix = np.arange(12).reshape(3, 4)
print(f"Sum (axis 0): {matrix.sum(axis=0)}")  # Sum columns
print(f"Sum (axis 1): {matrix.sum(axis=1)}")  # Sum rows
```

### Problem 4.4: Calculate correlation matrix
**Solution:**
```python
data = np.random.randn(100, 3)
corr_matrix = np.corrcoef(data.T)
print(corr_matrix)
```

### Problem 4.5: Matrix multiplication
**Solution:**
```python
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

result = np.dot(A, B)
# or result = A @ B
print(result)
```

---

## Solution Set 5: Random Numbers and Probability

### Problem 5.1: Generate 100 random numbers from normal distribution
**Solution:**
```python
values = np.random.normal(loc=0, scale=1, size=100)
print(f"Mean: {values.mean()}")
print(f"Std: {values.std()}")
```

### Problem 5.2: Generate 50 random integers between 1 and 6 (dice rolls)
**Solution:**
```python
dice_rolls = np.random.randint(1, 7, 50)
print(dice_rolls)

# Count frequency
unique, counts = np.unique(dice_rolls, return_counts=True)
print(dict(zip(unique, counts)))
```

### Problem 5.3: Shuffle array [1, 2, 3, 4, 5]
**Solution:**
```python
arr = np.array([1, 2, 3, 4, 5])
np.random.shuffle(arr)
print(arr)

# Or use permutation (doesn't modify original)
shuffled = np.random.permutation(np.array([1, 2, 3, 4, 5]))
```

### Problem 5.4: Sample 5 random items from ['A', 'B', 'C', 'D', 'E']
**Solution:**
```python
items = np.array(['A', 'B', 'C', 'D', 'E'])
sample = np.random.choice(items, 5, replace=False)
print(sample)
```

### Problem 5.5: Monte Carlo - Estimate π
**Solution:**
```python
np.random.seed(42)
n = 100000
x = np.random.uniform(-1, 1, n)
y = np.random.uniform(-1, 1, n)

distances = np.sqrt(x**2 + y**2)
inside = np.sum(distances <= 1)
pi_estimate = 4 * inside / n
print(f"Estimated π: {pi_estimate}")
print(f"Actual π: {np.pi}")
```

---

## Solution Set 6: Practical Applications

### Problem 6.1: Normalize array to range [0, 1]
**Solution:**
```python
arr = np.array([10, 20, 30, 40, 50])
normalized = (arr - arr.min()) / (arr.max() - arr.min())
print(normalized)
```

### Problem 6.2: Convert temperatures from Fahrenheit to Celsius
**Solution:**
```python
temps_f = np.array([32, 68, 86, 104, 212])
temps_c = (temps_f - 32) * 5/9
print(f"Celsius: {temps_c.round(1)}")
```

### Problem 6.3: Calculate grades statistics from score matrix
**Solution:**
```python
scores = np.array([[85, 92, 78],
                   [88, 95, 91],
                   [76, 82, 89]])

student_means = scores.mean(axis=1)
test_means = scores.mean(axis=0)

print(f"Student averages: {student_means}")
print(f"Test averages: {test_means}")
```

### Problem 6.4: Find outliers in data using z-score
**Solution:**
```python
data = np.array([1, 2, 3, 4, 5, 100])  # 100 is outlier
z_scores = np.abs((data - data.mean()) / data.std())
outliers = data[z_scores > 3]
print(f"Outliers: {outliers}")
```

### Problem 6.5: Generate synthetic dataset (100 samples, 5 features)
**Solution:**
```python
np.random.seed(42)
X = np.random.randn(100, 5)
y = (np.sum(X[:, :2], axis=1) > 0).astype(int)

print(f"Features shape: {X.shape}")
print(f"Target shape: {y.shape}")
print(f"Class distribution: {np.bincount(y)}")
```

---

## Key Takeaways

✓ NumPy is optimized for array operations
✓ Broadcasting allows operations on different shaped arrays
✓ Use vectorization instead of loops
✓ Indexing and slicing are fundamental
✓ Statistical functions work efficiently along axes
✓ Random number generation is crucial for ML
