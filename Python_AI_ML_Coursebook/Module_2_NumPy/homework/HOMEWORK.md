# Module 2: NumPy - Homework Assignments

## Homework Set 1: Array Creation and Properties

### Problem 1.1 (Easy): Array Attributes
Create arrays and explore their properties.

**Requirements:**
- Create a 1D array: [1, 2, 3, 4, 5]
- Create a 2D array (3x3) with numbers 1-9
- Print shape, size, ndim, dtype, itemsize for each
- Create array with specified dtype (int32, float64)

### Problem 1.2 (Medium): Array Creation Methods
Use different methods to create arrays.

**Requirements:**
- Create array of 10 zeros
- Create 5x5 array of ones
- Create array from 0 to 20 with step 2
- Create array with 10 evenly spaced numbers from 0 to 100
- Create 3x3 identity matrix
- Create random array (3x3) with values 0-1

### Problem 1.3 (Hard): Custom Array Generation
Create arrays based on specific patterns.

**Requirements:**
- Create array with values: [1, 2, 2, 3, 3, 3, 4, 4, 4, 4]
- Create 4x4 array where each element = row_index + col_index
- Create diagonal matrix with values [1, 2, 3, 4]

---

## Homework Set 2: Array Operations

### Problem 2.1 (Easy): Element-wise Operations
Perform basic operations on arrays.

**Requirements:**
- Create two arrays: [1, 2, 3] and [4, 5, 6]
- Perform: addition, subtraction, multiplication, division
- Square all elements
- Add 10 to all elements

### Problem 2.2 (Medium): Broadcasting
Understand and use broadcasting.

**Requirements:**
- Add scalar to array
- Add 1D array to 2D array (broadcasting)
- Multiply 3x3 array by 1D array (column-wise)
- Create 2D array where each row is multiplied by corresponding element

### Problem 2.3 (Hard): Aggregation Functions
Use aggregation functions across different axes.

**Requirements:**
- Create 4x4 random array
- Calculate sum along rows (axis=1)
- Calculate sum along columns (axis=0)
- Calculate mean of entire array
- Calculate cumulative sum

---

## Homework Set 3: Mathematical Functions

### Problem 3.1 (Easy): Basic Math
Apply mathematical functions.

**Requirements:**
- Create array [1, 2, 3, 4, 5]
- Apply: sqrt, exp, log, sin, cos
- Create array [-5, -2, 0, 2, 5] and apply abs()

### Problem 3.2 (Medium): Statistics
Calculate statistical measures.

**Requirements:**
- Create array with 100 random numbers
- Calculate: mean, median, std, variance, min, max
- Calculate percentiles (25th, 50th, 75th)
- Find values above and below mean

### Problem 3.3 (Hard): Linear Algebra
Matrix operations and linear algebra.

**Requirements:**
- Create two 3x3 matrices
- Matrix multiplication (dot product)
- Transpose
- Calculate determinant
- Calculate matrix inverse (if possible)

---

## Homework Set 4: Array Manipulation

### Problem 4.1 (Easy): Reshaping
Reshape and flatten arrays.

**Requirements:**
- Create 1D array with 12 elements
- Reshape to 3x4, 4x3, 2x2x3
- Flatten 2D array back to 1D
- Demonstrate reshape vs flatten

### Problem 4.2 (Medium): Concatenation
Combine and split arrays.

**Requirements:**
- Create two 1D arrays and concatenate
- Create two 2D arrays and stack (axis=0 and axis=1)
- Create array and split into multiple parts
- vstack and hstack operations

### Problem 4.3 (Hard): Advanced Indexing
Use fancy indexing and boolean masks.

**Requirements:**
- Create array [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
- Use fancy indexing to select [0, 2, 4, 6, 8] indices
- Use boolean mask to select even numbers
- Filter array by condition (values > 5)

---

## Homework Set 5: Random Numbers and Practical Applications

### Problem 5.1 (Medium): Random Number Generation
Generate and analyze random data.

**Requirements:**
- Generate 1000 random numbers (0-1)
- Generate random integers (1-100) shape (5x5)
- Generate random numbers from normal distribution
- Generate random numbers from different distributions

### Problem 5.2 (Hard): Data Analysis
Practical data analysis with NumPy.

**Requirements:**
- Generate synthetic dataset (100 points)
- Calculate statistics
- Find outliers (values > mean + 3*std)
- Normalize data (0-1 range)
- Standardize data (z-score)

### Problem 5.3 (Hard): Image-like Data
Work with 2D and 3D arrays.

**Requirements:**
- Create 10x10 random image-like array
- Apply operations: brightness adjustment, rotation simulation
- Create 3D array (RGB image simulation)
- Extract channels and perform operations

---

## Submission Guidelines

1. **File Naming:** `homework_2_yourname.py`
2. **Comments:** Explain each section
3. **Output:** Display results clearly
4. **Verification:** Test with different inputs

## Bonus Challenges

1. Implement matrix multiplication from scratch
2. Create image filters (blur, edge detection simulation)
3. Perform PCA-like dimension reduction manually
4. Solve system of linear equations

---

Great work! Move to Module 3: Pandas when ready. 🎉
