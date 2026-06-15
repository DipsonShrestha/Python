# Module 1: Python Basics - Homework Assignments

## Homework Set 1: Variables, Data Types, and Operators

### Problem 1.1 (Easy): Simple Calculator
Create a program that takes two numbers and performs basic arithmetic operations.

**Requirements:**
- Take input for two numbers
- Perform: addition, subtraction, multiplication, division, floor division, modulus, exponentiation
- Display results with appropriate formatting

**Starter Code:**
```python
num1 = 15
num2 = 4

# Your code here
```

**Expected Output:**
```
15 + 4 = 19
15 - 4 = 11
15 * 4 = 60
15 / 4 = 3.75
15 // 4 = 3
15 % 4 = 3
15 ** 4 = 50625
```

### Problem 1.2 (Easy): Temperature Converter
Write a program to convert between Celsius and Fahrenheit.

**Requirements:**
- Convert 0°C to Fahrenheit
- Convert 32°F to Celsius
- Verify using formulas: F = (C × 9/5) + 32, C = (F - 32) × 5/9

### Problem 1.3 (Medium): BMI Calculator
Calculate Body Mass Index and categorize health status.

**Requirements:**
- BMI formula: weight (kg) / (height (m))²
- Use values: weight = 70 kg, height = 1.75 m
- Categorize: Underweight (<18.5), Normal (18.5-24.9), Overweight (25-29.9), Obese (≥30)

---

## Homework Set 2: Control Flow

### Problem 2.1 (Easy): Voting Eligibility
Check if a person is eligible to vote.

**Requirements:**
- Accept age as input
- Person must be 18 or older to vote
- Display eligibility message
- Handle negative ages

### Problem 2.2 (Medium): Grade Calculator
Determine student grades based on score.

**Requirements:**
- Input: 5 test scores (0-100)
- Calculate average
- Grade scale: A (90-100), B (80-89), C (70-79), D (60-69), F (<60)
- Display average and letter grade

### Problem 2.3 (Medium): Number Guessing Game
Create a simple number guessing game.

**Requirements:**
- Pick a random number between 1 and 100
- Allow 7 attempts to guess
- Provide "Too high", "Too low", or "Correct" feedback
- Show number of attempts remaining
- Display result message

**Hint:**
```python
import random
secret = random.randint(1, 100)
```

### Problem 2.4 (Hard): Fibonacci Sequence
Print the first N Fibonacci numbers.

**Requirements:**
- Input: N (e.g., 10)
- Print first N Fibonacci numbers
- A Fibonacci number is the sum of two preceding ones: F(n) = F(n-1) + F(n-2)

**Expected Output (N=10):**
```
0, 1, 1, 2, 3, 5, 8, 13, 21, 34
```

---

## Homework Set 3: Data Structures

### Problem 3.1 (Easy): List Operations
Practice list manipulation.

**Requirements:**
- Create a list: [10, 20, 30, 40, 50]
- Append 60
- Remove 30
- Find index of 40
- Reverse the list
- Find maximum and minimum values
- Print each operation's result

### Problem 3.2 (Medium): Dictionary - Student Records
Create and manipulate student records.

**Requirements:**
- Create a dictionary for 3 students with: name, age, grade, GPA
- Add a 4th student
- Update one student's GPA
- Calculate average GPA of all students
- Display all student information

### Problem 3.3 (Medium): Set Operations - Student Preferences
Analyze student preferences.

**Requirements:**
- Group A likes: {Python, Java, C++}
- Group B likes: {Python, JavaScript, Ruby}
- Find common languages
- Find languages unique to Group A
- Find all languages preferred by at least one group

### Problem 3.4 (Hard): List Comprehension
Use list comprehensions for data transformation.

**Requirements:**
- Create list of squares: [1², 2², 3², ..., 10²]
- Create list of even numbers from 1-20
- Create nested list (3x3 multiplication table)
- Create list of strings converted to uppercase

**Expected Output:**
```
Squares: [1, 4, 9, 16, 25, 36, 49, 64, 81, 100]
Evens: [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]
Table: [[1, 2, 3], [2, 4, 6], [3, 6, 9]]
```

---

## Homework Set 4: Functions

### Problem 4.1 (Easy): Area Calculator
Create functions to calculate areas of different shapes.

**Requirements:**
- Function for circle area: π × r²
- Function for rectangle area: length × width
- Function for triangle area: (base × height) / 2
- Use appropriate parameters and return values

### Problem 4.2 (Medium): Prime Number Checker
Create a function to check if a number is prime.

**Requirements:**
- Function: is_prime(n)
- A prime number is divisible only by 1 and itself
- Test with: 2, 3, 4, 5, 10, 17, 20
- Expected: [True, True, False, True, False, True, False]

### Problem 4.3 (Medium): Password Validator
Create a comprehensive password validation function.

**Requirements:**
- Minimum 8 characters
- At least one uppercase letter
- At least one digit
- At least one special character (!@#$%^&*)
- Return True if valid, False otherwise
- Return list of validation errors

### Problem 4.4 (Hard): Recursive Functions
Implement recursive solutions.

**Requirements:**
- Factorial: factorial(5) should return 120
- Power: power(2, 8) should return 256
- Sum of list: sum_list([1, 2, 3, 4, 5]) should return 15

---

## Homework Set 5: Error Handling

### Problem 5.1 (Medium): Safe Calculator
Create a calculator with proper error handling.

**Requirements:**
- Take two numbers and operation (+, -, *, /)
- Handle: ZeroDivisionError, ValueError, TypeError
- Provide meaningful error messages
- Test with valid and invalid inputs

### Problem 5.2 (Hard): Bank Account System
Create a simple bank account with custom exceptions.

**Requirements:**
- Custom exceptions: InsufficientFundsError, InvalidAmountError
- Methods: deposit(), withdraw(), check_balance()
- Handle negative amounts
- Handle overdraft
- Display appropriate error messages

**Test Cases:**
- Valid deposit: account.deposit(1000)
- Valid withdraw: account.withdraw(200)
- Invalid withdraw: account.withdraw(-50)
- Insufficient funds: account.withdraw(5000)

---

## Homework Set 6: Mixed Problems

### Problem 6.1 (Medium): Word Frequency Counter
Count frequency of words in a sentence.

**Requirements:**
- Input: \"the quick brown fox jumps over the lazy dog the fox\"
- Count how many times each word appears
- Use a dictionary to store counts
- Display words sorted by frequency (highest first)
- Make it case-insensitive

**Expected Output:**
```
the: 3
fox: 2
quick: 1
brown: 1
...
```

### Problem 6.2 (Hard): Number Analysis
Comprehensive number analysis program.

**Requirements:**
- Input: list of numbers [45, 23, 89, 12, 67, 34, 90, 15]
- Calculate: mean, median, mode, standard deviation
- Find numbers above average
- Find numbers below average
- Display sorted list (ascending and descending)

### Problem 6.3 (Hard): Student Grade Management System
Comprehensive student management system.

**Requirements:**
- Store multiple students with multiple grades
- Functions to: add student, add grade, calculate average, display report
- Error handling for invalid inputs
- Display ranking (1st, 2nd, 3rd, etc.)
- Show class statistics (average, highest, lowest)

---

## Submission Guidelines

1. **File Naming:** `homework_1_yourname.py` (e.g., `homework_1_alice.py`)
2. **Code Comments:** Add comments explaining your logic
3. **Function Documentation:** Use docstrings for all functions
4. **Testing:** Test with multiple inputs, including edge cases
5. **Output:** Clearly display results with labels

## Grading Rubric

- **Correctness (50%):** Does the code work as required?
- **Code Quality (25%):** Is the code clean, readable, and well-commented?
- **Error Handling (15%):** Are edge cases and errors handled properly?
- **Documentation (10%):** Are functions documented and output clear?

## Bonus Challenges

1. Create a number guessing game with difficulty levels
2. Implement a simple expense tracker
3. Build a to-do list manager with persistence
4. Create a quiz application with scoring

---

## Additional Resources

- Practice on [HackerRank](https://www.hackerrank.com/domains/python)
- Try [LeetCode](https://leetcode.com/) easy problems
- Use [Python Tutor](https://pythontutor.com/) for debugging

Good luck! 🎯
