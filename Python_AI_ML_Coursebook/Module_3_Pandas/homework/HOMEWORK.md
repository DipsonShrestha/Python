# Module 3: Pandas - Homework Assignments

## Homework Set 1: Series and DataFrame Basics

### Problem 1.1 (Easy): Working with Series
Create and manipulate Pandas Series.

**Requirements:**
- Create Series from list, dict, NumPy array
- Access elements by label and position
- Perform basic operations (mean, sum, std)
- Apply mathematical functions

### Problem 1.2 (Easy): DataFrame Creation
Create DataFrames in various ways.

**Requirements:**
- Create DataFrame from dict of lists
- Create DataFrame from list of dicts
- Create DataFrame from NumPy array
- Access rows, columns, specific cells
- Get DataFrame info and describe

### Problem 1.3 (Medium): Data Inspection
Explore DataFrame structure and content.

**Requirements:**
- Use head(), tail(), shape, columns
- Use info(), describe(), dtypes
- Get unique values and value counts
- Identify missing data

---

## Homework Set 2: Data Cleaning

### Problem 2.1 (Medium): Missing Data
Handle missing values properly.

**Requirements:**
- Create DataFrame with NaN values
- Identify missing values
- Drop rows with missing values
- Fill missing values (forward fill, interpolation)
- Calculate statistics ignoring NaN

### Problem 2.2 (Medium): Data Quality
Improve data quality.

**Requirements:**
- Remove duplicate rows
- Standardize column names
- Convert data types
- Handle outliers
- Remove irrelevant columns

### Problem 2.3 (Hard): Data Transformation
Transform and normalize data.

**Requirements:**
- Normalize numerical columns (0-1)
- Standardize (z-score)
- Apply functions to columns
- Create new columns based on existing ones
- Binning continuous data

---

## Homework Set 3: Data Selection and Filtering

### Problem 3.1 (Easy): Selecting Data
Select specific data from DataFrame.

**Requirements:**
- Select single column
- Select multiple columns
- Select rows by index position (iloc)
- Select rows by label (loc)
- Select based on conditions (boolean indexing)

### Problem 3.2 (Medium): Filtering
Filter data based on criteria.

**Requirements:**
- Filter rows where value > threshold
- Filter rows with specific text values
- Combine multiple conditions
- Filter based on date ranges
- Get rows matching pattern

### Problem 3.3 (Hard): Complex Selection
Advanced data selection techniques.

**Requirements:**
- Use query() method for complex conditions
- Use isin() for multiple values
- Use between() for ranges
- Select using boolean arrays
- Get top N rows by column value

---

## Homework Set 4: Grouping and Aggregation

### Problem 4.1 (Medium): GroupBy Operations
Group data and aggregate.

**Requirements:**
- Group by single column
- Group by multiple columns
- Calculate aggregate functions (sum, mean, count)
- Apply custom aggregation
- Get group size

### Problem 4.2 (Medium): Statistical Analysis
Calculate group statistics.

**Requirements:**
- Calculate mean, median, std per group
- Calculate multiple statistics at once
- Find max/min per group
- Calculate percentiles per group
- Get ranking within groups

### Problem 4.3 (Hard): Advanced Grouping
Complex aggregation operations.

**Requirements:**
- Use agg() with multiple functions
- Named aggregations
- Transform within groups
- Rolling windows
- Expanding windows

---

## Homework Set 5: Merging and Joining

### Problem 5.1 (Medium): Concatenation
Combine DataFrames.

**Requirements:**
- Concatenate along rows (axis=0)
- Concatenate along columns (axis=1)
- Handle index alignment
- Use ignore_index parameter

### Problem 5.2 (Medium): Merging
Merge DataFrames (like SQL joins).

**Requirements:**
- Inner join
- Left join
- Right join
- Outer join
- Merge on multiple columns

### Problem 5.3 (Hard): Complex Joins
Advanced merging operations.

**Requirements:**
- Merge with different key names
- Self-join on DataFrame
- Merge multiple DataFrames
- Handle duplicate column names

---

## Homework Set 6: Practical Analysis Projects

### Project 1: Student Performance Analysis
**Requirements:**
- Load student data (or create sample)
- Clean and validate data
- Group by class/department
- Calculate average grades
- Identify top and bottom performers
- Create summary report

### Project 2: Sales Data Analysis
**Requirements:**
- Load sales data
- Filter by date range
- Calculate total sales by product/region
- Identify trends
- Create pivot table
- Calculate growth rates

### Project 3: Stock Price Analysis
**Requirements:**
- Load time series stock data
- Calculate daily returns
- Calculate rolling averages
- Identify trends
- Compare multiple stocks
- Create performance report

---

## Submission Guidelines

1. **File Naming:** `homework_3_yourname.py`
2. **Include:** Data loading, cleaning, analysis, visualization
3. **Documentation:** Explain your analysis
4. **Output:** Display key findings

## Bonus Challenges

1. Implement your own groupby logic
2. Handle complex data quality issues
3. Create a data validation framework
4. Implement missing data prediction

---

Great progress! Move to Module 4: Data Visualization. 📊
