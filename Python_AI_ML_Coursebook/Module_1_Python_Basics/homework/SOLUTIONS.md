# Module 1: Homework Solutions

## Problem 1.1 Solution: Simple Calculator

```python
num1 = 15
num2 = 4

print(f"{num1} + {num2} = {num1 + num2}")
print(f"{num1} - {num2} = {num1 - num2}")
print(f"{num1} * {num2} = {num1 * num2}")
print(f"{num1} / {num2} = {num1 / num2}")
print(f"{num1} // {num2} = {num1 // num2}")
print(f"{num1} % {num2} = {num1 % num2}")
print(f"{num1} ** {num2} = {num1 ** num2}")
```

## Problem 2.1 Solution: Voting Eligibility

```python
age = int(input("Enter your age: "))

if age < 0:
    print("Age cannot be negative!")
elif age >= 18:
    print(f"Age {age}: You are eligible to vote!")
else:
    years_until_eligible = 18 - age
    print(f"Age {age}: You are not eligible to vote. Wait {years_until_eligible} more years.")
```

## Problem 2.3 Solution: Number Guessing Game

```python
import random

secret = random.randint(1, 100)
attempts = 0
max_attempts = 7

print("Welcome to the Number Guessing Game!")
print("I'm thinking of a number between 1 and 100.")
print(f"You have {max_attempts} attempts to guess it.\n")

while attempts < max_attempts:
    attempts += 1
    guess = int(input(f"Attempt {attempts}/{max_attempts}: Guess a number: "))
    
    if guess < secret:
        print(f"Too low! Try higher. (Remaining: {max_attempts - attempts})")
    elif guess > secret:
        print(f"Too high! Try lower. (Remaining: {max_attempts - attempts})")
    else:
        print(f"Correct! You guessed the number {secret} in {attempts} attempts!")
        break
else:
    print(f"Game Over! The secret number was {secret}. Better luck next time!")
```

## Problem 3.2 Solution: Student Records

```python
students = {
    "S001": {"name": "Alice", "age": 20, "grade": "A", "gpa": 3.9},
    "S002": {"name": "Bob", "age": 21, "grade": "B", "gpa": 3.5},
    "S003": {"name": "Charlie", "age": 20, "grade": "A", "gpa": 3.8}
}

# Add 4th student
students["S004"] = {"name": "Diana", "age": 22, "grade": "A", "gpa": 3.95}

# Update one student's GPA
students["S002"]["gpa"] = 3.7

# Calculate average GPA
total_gpa = sum(s["gpa"] for s in students.values())
average_gpa = total_gpa / len(students)

print("Student Records:")
print("-" * 50)
for student_id, info in students.items():
    print(f"{student_id}: {info['name']}, Age: {info['age']}, Grade: {info['grade']}, GPA: {info['gpa']}")

print(f"\nAverage GPA: {average_gpa:.2f}")
```

## Problem 4.1 Solution: Area Calculator

```python
import math

def circle_area(radius):
    """Calculate area of a circle"""
    return math.pi * radius ** 2

def rectangle_area(length, width):
    """Calculate area of a rectangle"""
    return length * width

def triangle_area(base, height):
    """Calculate area of a triangle"""
    return (base * height) / 2

# Test the functions
print(f"Circle (r=5): {circle_area(5):.2f}")
print(f"Rectangle (5x10): {rectangle_area(5, 10):.2f}")
print(f"Triangle (base=5, height=8): {triangle_area(5, 8):.2f}")
```

## Problem 4.2 Solution: Prime Number Checker

```python
def is_prime(n):
    """Check if a number is prime"""
    if n < 2:
        return False
    if n == 2:
        return True
    if n % 2 == 0:
        return False
    
    for i in range(3, int(n ** 0.5) + 1, 2):
        if n % i == 0:
            return False
    return True

# Test
numbers = [2, 3, 4, 5, 10, 17, 20]
for num in numbers:
    print(f"{num}: {is_prime(num)}")
```

## Problem 4.3 Solution: Password Validator

```python
def validate_password(password):
    """Validate password with specific requirements"""
    errors = []
    
    if len(password) < 8:
        errors.append("Password must be at least 8 characters long")
    
    if not any(c.isupper() for c in password):
        errors.append("Password must contain at least one uppercase letter")
    
    if not any(c.isdigit() for c in password):
        errors.append("Password must contain at least one digit")
    
    special_chars = "!@#$%^&*"
    if not any(c in special_chars for c in password):
        errors.append(f"Password must contain at least one special character: {special_chars}")
    
    return len(errors) == 0, errors

# Test
passwords = ["weak", "Weak123", "Strong@Pass123", "Pass@123"]
for pwd in passwords:
    valid, errors = validate_password(pwd)
    print(f"\nPassword: {pwd}")
    print(f"Valid: {valid}")
    if errors:
        for error in errors:
            print(f"  - {error}")
```

## Problem 5.1 Solution: Safe Calculator

```python
def calculate(num1, num2, operation):
    """Perform calculation with error handling"""
    try:
        a = float(num1)
        b = float(num2)
        
        if operation == '+':
            return a + b
        elif operation == '-':
            return a - b
        elif operation == '*':
            return a * b
        elif operation == '/':
            if b == 0:
                raise ZeroDivisionError("Cannot divide by zero")
            return a / b
        else:
            raise ValueError(f"Invalid operation: {operation}")
    
    except ValueError as e:
        if "could not convert" in str(e):
            raise ValueError("Inputs must be numbers")
        raise
    except TypeError:
        raise TypeError("Invalid input types")

# Test
try:
    result = calculate(10, 2, '/')
    print(f"Result: {result}")
except Exception as e:
    print(f"Error: {e}")
```

## Problem 6.1 Solution: Word Frequency Counter

```python
def count_word_frequency(sentence):
    """Count frequency of each word in a sentence"""
    words = sentence.lower().split()
    frequency = {}
    
    for word in words:
        frequency[word] = frequency.get(word, 0) + 1
    
    # Sort by frequency (descending)
    sorted_freq = sorted(frequency.items(), key=lambda x: x[1], reverse=True)
    
    return sorted_freq

# Test
sentence = "the quick brown fox jumps over the lazy dog the fox"
freq = count_word_frequency(sentence)

print("Word Frequency:")
for word, count in freq:
    print(f"{word}: {count}")
```

## Problem 6.2 Solution: Number Analysis

```python
import statistics

def analyze_numbers(numbers):
    """Analyze a list of numbers"""
    mean = statistics.mean(numbers)
    median = statistics.median(numbers)
    mode = statistics.mode(numbers)
    std_dev = statistics.stdev(numbers)
    
    above_average = [n for n in numbers if n > mean]
    below_average = [n for n in numbers if n < mean]
    
    return {
        'mean': mean,
        'median': median,
        'mode': mode,
        'std_dev': std_dev,
        'above_average': above_average,
        'below_average': below_average
    }

# Test
numbers = [45, 23, 89, 12, 67, 34, 90, 15]
analysis = analyze_numbers(numbers)

print(f"Mean: {analysis['mean']:.2f}")
print(f"Median: {analysis['median']}")
print(f"Mode: {analysis['mode']}")
print(f"Std Dev: {analysis['std_dev']:.2f}")
print(f"Above Average: {analysis['above_average']}")
print(f"Below Average: {analysis['below_average']}")
```

---

## Key Learning Points

1. **Variables and Operations:** Understand how Python handles different data types
2. **Control Flow:** Use conditions and loops effectively
3. **Data Structures:** Choose appropriate data structures for your problem
4. **Functions:** Write reusable, well-documented functions
5. **Error Handling:** Always anticipate and handle errors gracefully

## Common Mistakes to Avoid

1. ❌ Using `=` instead of `==` for comparison
2. ❌ Forgetting colons after if/for/while statements
3. ❌ Mixing tabs and spaces for indentation
4. ❌ Not handling edge cases (empty lists, zero, negative numbers)
5. ❌ Modifying lists while iterating through them

## Next Steps

- Review any solutions you didn't fully understand
- Try modifying the problems to add new features
- Attempt the bonus challenges
- Move on to Module 2: NumPy

Great job completing Module 1! 🎉
