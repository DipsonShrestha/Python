"""
Module 1: Example 3 - Data Structures (Lists, Tuples, Dictionaries, Sets)
==========================================================================
This file covers Python's fundamental data structures.
"""

# ============================================================================
# 1. LISTS
# ============================================================================

print("=" * 50)
print("LISTS")
print("=" * 50)

# Creating lists
empty_list = []
numbers = [1, 2, 3, 4, 5]
mixed_list = [1, "hello", 3.14, True]
nested_list = [[1, 2], [3, 4], [5, 6]]

print(f"Numbers: {numbers}")
print(f"Mixed list: {mixed_list}")

# List indexing (0-based)
print(f"\nFirst element: {numbers[0]}")  # 1
print(f"Last element: {numbers[-1]}")  # 5
print(f"Element at index 2: {numbers[2]}")  # 3

# List slicing [start:stop:step]
print(f"\nFirst 3 elements: {numbers[0:3]}")  # [1, 2, 3]
print(f"From index 2 to end: {numbers[2:]}")  # [3, 4, 5]
print(f"Every 2nd element: {numbers[::2]}")  # [1, 3, 5]
print(f"Reversed: {numbers[::-1]}")  # [5, 4, 3, 2, 1]

# List modification
print(f"\n--- Modifying lists ---")
fruits = ["apple", "banana", "cherry"]
print(f"Original: {fruits}")

# Append (add to end)
fruits.append("date")
print(f"After append('date'): {fruits}")

# Insert at specific position
fruits.insert(1, "avocado")
print(f"After insert(1, 'avocado'): {fruits}")

# Remove element by value
fruits.remove("banana")
print(f"After remove('banana'): {fruits}")

# Pop element by index (returns removed element)
removed = fruits.pop()  # Remove last element
print(f"After pop(): {fruits}, removed: {removed}")

# Extend list with another list
fruits.extend(["elderberry", "fig"])
print(f"After extend(['elderberry', 'fig']): {fruits}")

# List length and checking membership
print(f"\nLength of list: {len(fruits)}")
print(f"Is 'apple' in list? {'apple' in fruits}")
print(f"Is 'grape' in list? {'grape' in fruits}")

# List methods
numbers = [3, 1, 4, 1, 5, 9, 2, 6]
print(f"\n--- List methods ---")
print(f"Original: {numbers}")
print(f"Count of 1: {numbers.count(1)}")
print(f"Index of 5: {numbers.index(5)}")
numbers_copy = numbers.copy()
numbers_copy.sort()
print(f"Sorted: {numbers_copy}")
print(f"Max: {max(numbers)}, Min: {min(numbers)}, Sum: {sum(numbers)}")

# ============================================================================
# 2. TUPLES
# ============================================================================

print("\n" + "=" * 50)
print("TUPLES")
print("=" * 50)

# Creating tuples
empty_tuple = ()
single_tuple = (1,)  # Comma is important for single element
coordinates = (10, 20)
colors = ("red", "green", "blue")
nested_tuple = ((1, 2), (3, 4), (5, 6))

print(f"Coordinates: {coordinates}")
print(f"Colors: {colors}")

# Tuple indexing and slicing (same as lists)
print(f"\nFirst color: {colors[0]}")
print(f"Last color: {colors[-1]}")
print(f"First two colors: {colors[0:2]}")

# Tuple unpacking
x, y = coordinates
print(f"\nUnpacking coordinates: x={x}, y={y}")

r, g, b = colors
print(f"Unpacking colors: r={r}, g={g}, b={b}")

# Tuples are immutable
print(f"\n--- Tuples are immutable ---")
print(f"Original tuple: {colors}")
# colors[0] = "yellow"  # This would raise an error: TypeError

# Tuple operations
print(f"Length: {len(colors)}")
print(f"'red' in colors? {'red' in colors}")
print(f"'pink' in colors? {'pink' in colors}")

# Tuple concatenation
combined = coordinates + (30,)
print(f"Concatenation: {coordinates} + (30,) = {combined}")

# ============================================================================
# 3. DICTIONARIES
# ============================================================================

print("\n" + "=" * 50)
print("DICTIONARIES")
print("=" * 50)

# Creating dictionaries
empty_dict = {}
student = {"name": "Alice", "age": 20, "grade": "A"}
print(f"Student: {student}")

# Accessing values by key
print(f"\nStudent name: {student['name']}")
print(f"Student age: {student['age']}")

# Using get() method (safer)
print(f"Grade: {student.get('grade')}")
print(f"City (not present): {student.get('city', 'Not specified')}")

# Adding/modifying key-value pairs
student["gpa"] = 3.8
print(f"\nAfter adding GPA: {student}")

student["age"] = 21
print(f"After updating age: {student}")

# Deleting key-value pairs
del student["grade"]
print(f"After deleting grade: {student}")

# Dictionary methods
print(f"\n--- Dictionary methods ---")
person = {"name": "Bob", "age": 30, "city": "NYC"}
print(f"Keys: {list(person.keys())}")
print(f"Values: {list(person.values())}")
print(f"Items: {list(person.items())}")

# Iterating through dictionary
print(f"\n--- Iterating ---")
for key, value in person.items():
    print(f"  {key}: {value}")

# Dictionary comprehension
print(f"\n--- Dictionary comprehension ---")
squares = {x: x**2 for x in range(1, 6)}
print(f"Squares: {squares}")

# Nested dictionaries
employees = {
    "emp1": {"name": "Alice", "department": "IT"},
    "emp2": {"name": "Bob", "department": "HR"},
    "emp3": {"name": "Charlie", "department": "Finance"}
}
print(f"\nEmployee 1 name: {employees['emp1']['name']}")

# ============================================================================
# 4. SETS
# ============================================================================

print("\n" + "=" * 50)
print("SETS")
print("=" * 50)

# Creating sets
empty_set = set()  # {} creates empty dict, not set
numbers_set = {1, 2, 3, 4, 5}
colors_set = {"red", "green", "blue"}

print(f"Numbers set: {numbers_set}")
print(f"Colors set: {colors_set}")

# Sets don't have duplicates
duplicates = {1, 2, 2, 3, 3, 3, 4, 4, 4, 4}
print(f"\nSet with duplicates removed: {duplicates}")

# Set operations
print(f"\n--- Set operations ---")
set_a = {1, 2, 3, 4}
set_b = {3, 4, 5, 6}

print(f"Set A: {set_a}")
print(f"Set B: {set_b}")
print(f"Union (A | B): {set_a | set_b}")  # All elements from both
print(f"Intersection (A & B): {set_a & set_b}")  # Common elements
print(f"Difference (A - B): {set_a - set_b}")  # In A but not in B
print(f"Symmetric difference (A ^ B): {set_a ^ set_b}")  # In either but not both

# Set membership
print(f"\n3 in set_a? {3 in set_a}")
print(f"7 in set_a? {7 in set_a}")

# Set methods
numbers = {1, 2, 3}
print(f"\n--- Set methods ---")
print(f"Original: {numbers}")

numbers.add(4)
print(f"After add(4): {numbers}")

numbers.remove(2)
print(f"After remove(2): {numbers}")

numbers.discard(10)  # No error if element doesn't exist
print(f"After discard(10): {numbers}")

# Set comprehension
print(f"\nSet comprehension (squares 1-5): {x**2 for x in range(1, 6)}")

# ============================================================================
# 5. LIST COMPREHENSION
# ============================================================================

print("\n" + "=" * 50)
print("LIST COMPREHENSION")
print("=" * 50)

# Basic list comprehension
squares = [x**2 for x in range(1, 6)]
print(f"Squares: {squares}")

# With condition
evens = [x for x in range(1, 11) if x % 2 == 0]
print(f"Even numbers (1-10): {evens}")

# Nested list comprehension
matrix = [[i*j for j in range(1, 4)] for i in range(1, 4)]
print(f"Matrix: {matrix}")

# ============================================================================
# 6. PRACTICAL EXAMPLES
# ============================================================================

print("\n" + "=" * 50)
print("PRACTICAL EXAMPLES")
print("=" * 50)

# Example 1: Grade analysis
grades = [85, 92, 78, 95, 88, 76, 91, 89, 82, 94]
print(f"\n--- Grade Analysis ---")
print(f"Grades: {grades}")
print(f"Average: {sum(grades) / len(grades):.2f}")
print(f"Highest: {max(grades)}")
print(f"Lowest: {min(grades)}")
print(f"Passing grades (>80): {[g for g in grades if g > 80]}")

# Example 2: Unique words in sentence
sentence = "the quick brown fox jumps over the lazy dog"
words = sentence.split()
unique_words = set(words)
print(f"\n--- Unique words ---")
print(f"Total words: {len(words)}")
print(f"Unique words: {len(unique_words)}")
print(f"Unique: {unique_words}")

# Example 3: Student records
students = [
    {"name": "Alice", "math": 90, "english": 85},
    {"name": "Bob", "math": 78, "english": 92},
    {"name": "Charlie", "math": 88, "english": 79}
]
print(f"\n--- Student Records ---")
for student in students:
    avg = (student["math"] + student["english"]) / 2
    print(f"{student['name']}: Average = {avg:.1f}")

print("\n✓ Module 1 Example 3 completed!")
