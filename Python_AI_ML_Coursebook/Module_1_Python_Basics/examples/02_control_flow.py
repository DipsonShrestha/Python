"""
Module 1: Example 2 - Control Flow (if, for, while)
====================================================
This file covers conditional statements and loops for controlling program flow.
"""

# ============================================================================
# 1. IF/ELIF/ELSE STATEMENTS
# ============================================================================

print("=" * 50)
print("CONDITIONAL STATEMENTS (if/elif/else)")
print("=" * 50)

# Simple if statement
age = 20
if age >= 18:
    print(f"Age {age}: You are an adult")

# if-else statement
temperature = 15
if temperature > 20:
    print("It's warm outside")
else:
    print("It's cold outside")

# if-elif-else statement
score = 85
if score >= 90:
    grade = 'A'
elif score >= 80:
    grade = 'B'
elif score >= 70:
    grade = 'C'
elif score >= 60:
    grade = 'D'
else:
    grade = 'F'

print(f"Score: {score}, Grade: {grade}")

# Nested if statements
username = "admin"
password = "secret123"
login_attempt_user = "admin"
login_attempt_pass = "secret123"

if login_attempt_user == username:
    print("Username is correct")
    if login_attempt_pass == password:
        print("Password is correct - Login successful!")
    else:
        print("Password is incorrect")
else:
    print("Username not found")

# ============================================================================
# 2. TERNARY OPERATOR (Conditional Expression)
# ============================================================================

print("\n" + "=" * 50)
print("TERNARY OPERATOR")
print("=" * 50)

# Syntax: value_if_true if condition else value_if_false
age = 16
status = "Adult" if age >= 18 else "Minor"
print(f"Age {age}: {status}")

# Nested ternary (less readable)
score = 75
result = "Excellent" if score >= 90 else "Good" if score >= 80 else "Average" if score >= 70 else "Poor"
print(f"Score {score}: {result}")

# ============================================================================
# 3. FOR LOOPS
# ============================================================================

print("\n" + "=" * 50)
print("FOR LOOPS")
print("=" * 50)

# Basic for loop with range
print("\n--- Loop from 1 to 5 ---")
for i in range(1, 6):
    print(f"Number: {i}")

# range(stop) - 0 to stop-1
print("\n--- range(5) gives 0 to 4 ---")
for i in range(5):
    print(i, end=" ")
print()

# range(start, stop, step)
print("\n--- range(0, 10, 2) - even numbers ---")
for i in range(0, 10, 2):
    print(i, end=" ")
print()

# Looping through strings
print("\n--- Loop through string ---")
word = "Python"
for char in word:
    print(char, end=" ")
print()

# Looping through lists
print("\n--- Loop through list ---")
fruits = ["Apple", "Banana", "Cherry"]
for fruit in fruits:
    print(f"- {fruit}")

# Loop with enumerate (get index and value)
print("\n--- Loop with enumerate ---")
for index, fruit in enumerate(fruits, 1):  # Start counting from 1
    print(f"{index}. {fruit}")

# Looping through dictionary
print("\n--- Loop through dictionary ---")
person = {"name": "Alice", "age": 25, "city": "NYC"}
for key, value in person.items():
    print(f"{key}: {value}")

# ============================================================================
# 4. WHILE LOOPS
# ============================================================================

print("\n" + "=" * 50)
print("WHILE LOOPS")
print("=" * 50)

# Basic while loop
print("\n--- Count from 1 to 5 ---")
count = 1
while count <= 5:
    print(f"Count: {count}")
    count += 1

# While loop with user input
print("\n--- Countdown ---")
countdown = 3
while countdown > 0:
    print(f"T-{countdown}...")
    countdown -= 1
print("Blastoff! 🚀")

# ============================================================================
# 5. LOOP CONTROL: break, continue, pass
# ============================================================================

print("\n" + "=" * 50)
print("LOOP CONTROL")
print("=" * 50)

# break statement (exit loop)
print("\n--- break: Find first even number ---")
for i in range(1, 10):
    if i % 2 == 0:
        print(f"Found even number: {i}")
        break

# continue statement (skip current iteration)
print("\n--- continue: Skip odd numbers ---")
for i in range(1, 6):
    if i % 2 != 0:  # If odd
        continue  # Skip to next iteration
    print(f"Even number: {i}")

# pass statement (do nothing)
print("\n--- pass: placeholder ---")
for i in range(3):
    if i == 1:
        pass  # Do nothing, placeholder for future code
    else:
        print(f"Iteration {i}")

# ============================================================================
# 6. NESTED LOOPS
# ============================================================================

print("\n" + "=" * 50)
print("NESTED LOOPS")
print("=" * 50)

# Multiplication table
print("\n--- Multiplication Table (3x3) ---")
for i in range(1, 4):
    for j in range(1, 4):
        print(f"{i}*{j}={i*j}", end="\t")
    print()  # Newline after each row

# Pattern printing
print("\n--- Triangle Pattern ---")
for i in range(1, 6):
    print("*" * i)

# ============================================================================
# 7. for-else and while-else
# ============================================================================

print("\n" + "=" * 50)
print("FOR-ELSE AND WHILE-ELSE")
print("=" * 50)

# for-else: else executes if loop completes without break
print("\n--- for-else: Search for number ---")
numbers = [1, 3, 5, 7, 9]
search = 4
for num in numbers:
    if num == search:
        print(f"Found {search}!")
        break
else:
    print(f"{search} not found in list")

# while-else
print("\n--- while-else: Search in range ---")
value = 0
found = False
while value < 5:
    if value == 3:
        found = True
        break
    value += 1
else:
    print("Loop completed without finding 3")

# ============================================================================
# 8. PRACTICAL EXAMPLES
# ============================================================================

print("\n" + "=" * 50)
print("PRACTICAL EXAMPLES")
print("=" * 50)

# Example 1: Check if number is prime
print("\n--- Check if number is prime ---")
num = 17
is_prime = True
if num < 2:
    is_prime = False
else:
    for i in range(2, int(num ** 0.5) + 1):
        if num % i == 0:
            is_prime = False
            break

print(f"{num} is {'prime' if is_prime else 'not prime'}")

# Example 2: Calculate factorial
print("\n--- Calculate factorial ---")
n = 5
factorial = 1
for i in range(1, n + 1):
    factorial *= i

print(f"Factorial of {n} = {factorial}")

# Example 3: Sum of numbers
print("\n--- Sum of numbers (1 to 100) ---")
total = 0
for i in range(1, 101):
    total += i
print(f"Sum: {total}")

# Example 4: FizzBuzz
print("\n--- FizzBuzz (1 to 15) ---")
for i in range(1, 16):
    if i % 15 == 0:
        print("FizzBuzz", end=" ")
    elif i % 3 == 0:
        print("Fizz", end=" ")
    elif i % 5 == 0:
        print("Buzz", end=" ")
    else:
        print(i, end=" ")
print()

# Example 5: Grade distribution
print("\n--- Grade distribution ---")
grades = [85, 92, 78, 95, 88, 76, 91, 89]
count_a = count_b = count_c = count_d = count_f = 0

for grade in grades:
    if grade >= 90:
        count_a += 1
    elif grade >= 80:
        count_b += 1
    elif grade >= 70:
        count_c += 1
    elif grade >= 60:
        count_d += 1
    else:
        count_f += 1

print(f"A: {count_a}, B: {count_b}, C: {count_c}, D: {count_d}, F: {count_f}")

print("\n✓ Module 1 Example 2 completed!")
