"""
Module 1: Example 1 - Variables, Data Types, and Operators
==========================================================
This file covers fundamental concepts of variables, data types, and operators in Python.
"""

# ============================================================================
# 1. VARIABLES AND NAMING CONVENTIONS
# ============================================================================

# Variable assignment
age = 25
name = "Alice"
height = 5.8
is_student = True

# Python naming conventions (PEP 8)
# - Use lowercase with underscores for variables: my_variable
# - Use UPPERCASE for constants: MAX_SIZE = 100
# - Avoid single letter variables (except i, j, k in loops)

first_name = "John"
last_name = "Doe"
MAX_ATTEMPTS = 5

# Multiple assignment
x, y, z = 1, 2, 3
a = b = c = 0  # All variables assigned same value

print("Variables created:")
print(f"age: {age}, name: {name}, height: {height}, is_student: {is_student}")

# ============================================================================
# 2. DATA TYPES
# ============================================================================

# Integer type (whole numbers)
integer_value = 42
negative_integer = -15
large_number = 1_000_000  # Underscores for readability

# Float type (decimal numbers)
pi = 3.14159
scientific_notation = 2.5e-3  # 0.0025
negative_float = -98.7

# String type (text)
single_quoted = 'Hello'
double_quoted = "World"
multi_line_string = """This is a multi-line
string that spans multiple
lines without escaping."""

# String escape sequences
escaped_string = "Hello\nWorld\tTab\\"  # \n = newline, \t = tab, \\ = backslash

# Boolean type (True/False)
is_valid = True
is_empty = False

# Type checking
print("\n--- Type Checking ---")
print(f"Type of {integer_value}: {type(integer_value)}")
print(f"Type of {pi}: {type(pi)}")
print(f"Type of '{name}': {type(name)}")
print(f"Type of {is_student}: {type(is_student)}")

# Type conversion
print("\n--- Type Conversion ---")
string_to_int = int("123")  # Convert string to integer
string_to_float = float("3.14")  # Convert string to float
int_to_string = str(42)  # Convert integer to string
int_to_bool = bool(1)  # Convert to boolean (0=False, non-zero=True)

print(f"String '123' to int: {string_to_int}")
print(f"String '3.14' to float: {string_to_float}")
print(f"Integer 42 to string: {int_to_string}")

# ============================================================================
# 3. ARITHMETIC OPERATORS
# ============================================================================

print("\n--- Arithmetic Operators ---")
a, b = 15, 4

addition = a + b  # 19
subtraction = a - b  # 11
multiplication = a * b  # 60
division = a / b  # 3.75 (always returns float)
floor_division = a // b  # 3 (integer division, rounds down)
modulus = a % b  # 3 (remainder)
exponentiation = a ** b  # 50625 (15^4)

print(f"Addition: {a} + {b} = {addition}")
print(f"Subtraction: {a} - {b} = {subtraction}")
print(f"Multiplication: {a} * {b} = {multiplication}")
print(f"Division: {a} / {b} = {division}")
print(f"Floor Division: {a} // {b} = {floor_division}")
print(f"Modulus: {a} % {b} = {modulus}")
print(f"Exponentiation: {a} ** {b} = {exponentiation}")

# Operator precedence (PEMDAS): Parentheses, Exponents, Multiplication/Division, Addition/Subtraction
result = 2 + 3 * 4  # 14, not 20
correct = (2 + 3) * 4  # 20

# ============================================================================
# 4. COMPARISON OPERATORS
# ============================================================================

print("\n--- Comparison Operators ---")
print(f"10 == 10: {10 == 10}")  # Equal to (True)
print(f"10 != 5: {10 != 5}")  # Not equal to (True)
print(f"10 > 5: {10 > 5}")  # Greater than (True)
print(f"10 < 5: {10 < 5}")  # Less than (False)
print(f"10 >= 10: {10 >= 10}")  # Greater than or equal (True)
print(f"10 <= 5: {10 <= 5}")  # Less than or equal (False)

# String comparison (lexicographic order)
print(f"\n'apple' < 'banana': {'apple' < 'banana'}")  # True (alphabetically)
print(f"'abc' == 'abc': {'abc' == 'abc'}")  # True

# ============================================================================
# 5. LOGICAL OPERATORS
# ============================================================================

print("\n--- Logical Operators ---")
x, y = True, False

# AND operator (both must be True)
print(f"True and False: {x and y}")  # False
print(f"True and True: {x and True}")  # True

# OR operator (at least one must be True)
print(f"True or False: {x or y}")  # True
print(f"False or False: {y or False}")  # False

# NOT operator (negation)
print(f"not True: {not x}")  # False
print(f"not False: {not y}")  # True

# Practical examples
age = 25
is_employed = True
has_license = True

can_drive = age >= 18 and has_license
print(f"\nCan drive (age >= 18 AND has license): {can_drive}")

can_work = age >= 16 and (is_employed or age >= 18)
print(f"Can work: {can_work}")

# ============================================================================
# 6. ASSIGNMENT OPERATORS
# ============================================================================

print("\n--- Assignment Operators ---")
num = 10

# Compound assignment operators
num += 5  # num = num + 5 (15)
print(f"After += 5: {num}")

num -= 3  # num = num - 3 (12)
print(f"After -= 3: {num}")

num *= 2  # num = num * 2 (24)
print(f"After *= 2: {num}")

num //= 4  # num = num // 4 (6)
print(f"After //= 4: {num}")

# ============================================================================
# 7. STRING OPERATIONS
# ============================================================================

print("\n--- String Operations ---")
first = "John"
last = "Doe"

# Concatenation
full_name = first + " " + last
print(f"Concatenation: {full_name}")

# Repetition
stars = "*" * 10
print(f"Repetition: {stars}")

# String length
print(f"Length of '{full_name}': {len(full_name)}")

# String indexing (0-based)
word = "Python"
print(f"First character of '{word}': {word[0]}")  # P
print(f"Last character of '{word}': {word[-1]}")  # n

# String slicing [start:end:step]
print(f"Characters 0-3 of '{word}': {word[0:3]}")  # Pyt
print(f"Every 2nd character of '{word}': {word[::2]}")  # Pto

# String methods
text = "  Hello World  "
print(f"Original: '{text}'")
print(f"Lower: '{text.lower()}'")
print(f"Upper: '{text.upper()}'")
print(f"Stripped: '{text.strip()}'")
print(f"Replaced: '{text.replace('World', 'Python')}'")
print(f"Split: {text.split()}")

# ============================================================================
# 8. CHAINING COMPARISONS
# ============================================================================

print("\n--- Chaining Comparisons ---")
age = 25
print(f"Is age between 18 and 65? {18 <= age <= 65}")  # True
print(f"Is age 25 or 30 or 35? {age in [25, 30, 35]}")  # True

# ============================================================================
# 9. PRACTICAL EXERCISE
# ============================================================================

print("\n--- Practical Exercise ---")
# Calculate the area and perimeter of a rectangle
length = 10
width = 5

area = length * width
perimeter = 2 * (length + width)

print(f"Rectangle dimensions: {length} x {width}")
print(f"Area: {area} square units")
print(f"Perimeter: {perimeter} units")

# Calculate percentage
total_students = 120
passed_students = 95
percentage = (passed_students / total_students) * 100

print(f"\nStudent performance: {passed_students}/{total_students} = {percentage:.2f}%")

print("\n✓ Module 1 Example 1 completed!")
