"""
Module 2: Example 5 - Random Number Generation and Probability
==============================================================
Master NumPy's random number generation capabilities.
"""

import numpy as np

print("=" * 60)
print("MODULE 2: RANDOM NUMBER GENERATION")
print("=" * 60)

# ============================================================================
# 1. BASICS OF RANDOM NUMBER GENERATION
# ============================================================================

print("\n" + "=" * 60)
print("1. BASICS OF RANDOM NUMBER GENERATION")
print("=" * 60)

# Why randomness is important
print("\n--- Why Use Random Numbers? ---")
print("""
Random number generation is crucial for:
- Shuffling data (train/test split)
- Monte Carlo simulations
- Stochastic optimization
- Sampling from distributions
- Game development
- Scientific simulations
""")

# Seeding for reproducibility
print("\n--- Seeding for Reproducibility ---")
print("Without seed (different each time):")
print(f"Random value 1: {np.random.rand():.3f}")
print(f"Random value 2: {np.random.rand():.3f}")

print("\nWith seed (same each time):")
np.random.seed(42)
print(f"Random value 1: {np.random.rand():.3f}")
np.random.seed(42)
print(f"Random value 2: {np.random.rand():.3f}")

# ============================================================================
# 2. UNIFORM DISTRIBUTION
# ============================================================================

print("\n" + "=" * 60)
print("2. UNIFORM DISTRIBUTION")
print("=" * 60)

np.random.seed(42)

# rand - uniform distribution [0, 1)
print("\n--- np.random.rand() [0, 1) ---")
values = np.random.rand(5)
print(f"5 random values: {values.round(3)}")

values_2d = np.random.rand(3, 3)
print(f"3x3 random matrix:\n{values_2d.round(2)}")

# uniform - uniform distribution with custom range
print("\n--- np.random.uniform(low, high) ---")
values = np.random.uniform(0, 10, 5)
print(f"5 values between 0-10: {values.round(2)}")

values = np.random.uniform(1, 6, (2, 3))
print(f"2x3 values between 1-6:\n{values.round(2)}")

# randint - random integers
print("\n--- np.random.randint(low, high) ---")
values = np.random.randint(1, 7, 10)
print(f"10 dice rolls (1-6): {values}")

values = np.random.randint(0, 2, 10)
print(f"10 coin flips (0-1): {values}")

# ============================================================================
# 3. NORMAL (GAUSSIAN) DISTRIBUTION
# ============================================================================

print("\n" + "=" * 60)
print("3. NORMAL (GAUSSIAN) DISTRIBUTION")
print("=" * 60)

# Standard normal distribution (mean=0, std=1)
print("\n--- Standard Normal N(0,1) ---")
np.random.seed(42)
values = np.random.randn(5)
print(f"5 standard normal values: {values.round(3)}")

# Normal distribution with custom mean and std
print("\n--- Normal Distribution with μ and σ ---")
mu, sigma = 100, 15
values = np.random.normal(mu, sigma, 5)
print(f"5 values from N(100, 15): {values.round(1)}")

# Distribution characteristics
print("\n--- Distribution Characteristics ---")
np.random.seed(42)
samples = np.random.normal(0, 1, 10000)
print(f"10,000 samples from N(0,1):")
print(f"  Mean: {samples.mean():.3f} (expected: 0)")
print(f"  Std Dev: {samples.std():.3f} (expected: 1)")
print(f"  Min: {samples.min():.3f}")
print(f"  Max: {samples.max():.3f}")

# ============================================================================
# 4. OTHER DISTRIBUTIONS
# ============================================================================

print("\n" + "=" * 60)
print("4. OTHER COMMON DISTRIBUTIONS")
print("=" * 60)

np.random.seed(42)

# Exponential distribution
print("\n--- Exponential Distribution ---")
values = np.random.exponential(scale=1.0, size=5)
print(f"Exponential values (λ=1): {values.round(3)}")

# Poisson distribution
print("\n--- Poisson Distribution ---")
values = np.random.poisson(lam=3, size=10)
print(f"Poisson values (λ=3): {values}")
print("Use case: Count of events (e.g., customer arrivals)")

# Binomial distribution
print("\n--- Binomial Distribution ---")
values = np.random.binomial(n=10, p=0.5, size=10)
print(f"Binomial (n=10, p=0.5) - 10 trials: {values}")
print("Use case: Number of successes in n trials")

# Beta distribution
print("\n--- Beta Distribution ---")
values = np.random.beta(a=2, b=5, size=5)
print(f"Beta (a=2, b=5): {values.round(3)}")
print("Use case: Probabilities and proportions")

# Gamma distribution
print("\n--- Gamma Distribution ---")
values = np.random.gamma(shape=2, scale=2, size=5)
print(f"Gamma (shape=2, scale=2): {values.round(2)}")

# Chi-squared distribution
print("\n--- Chi-Squared Distribution ---")
values = np.random.chisquare(df=2, size=5)
print(f"Chi-squared (df=2): {values.round(2)}")

# ============================================================================
# 5. PERMUTATIONS AND SAMPLING
# ============================================================================

print("\n" + "=" * 60)
print("5. PERMUTATIONS AND SAMPLING")
print("=" * 60)

# Shuffle - randomize order
print("\n--- Shuffle ---")
arr = np.arange(10)
print(f"Original: {arr}")
np.random.shuffle(arr)
print(f"Shuffled: {arr}")

# Permutation - returns new shuffled array
print("\n--- Permutation ---")
arr = np.arange(10)
perm = np.random.permutation(arr)
print(f"Original: {arr}")
print(f"Permutation: {perm}")

# Choice - sample with/without replacement
print("\n--- Choice - Sampling ---")
options = np.array(['A', 'B', 'C', 'D', 'E'])
print(f"Options: {options}")

sample = np.random.choice(options, 5)
print(f"Sample 5 with replacement: {sample}")

sample = np.random.choice(options, 3, replace=False)
print(f"Sample 3 without replacement: {sample}")

# Weighted sampling
print("\n--- Weighted Sampling ---")
options = np.array([1, 2, 3, 4, 5])
weights = np.array([0.5, 0.25, 0.1, 0.1, 0.05])
sample = np.random.choice(options, 10, p=weights)
print(f"Weighted sample: {sample}")

# ============================================================================
# 6. RANDOM MATRICES AND ARRAYS
# ============================================================================

print("\n" + "=" * 60)
print("6. RANDOM MATRICES AND ARRAYS")
print("=" * 60)

np.random.seed(42)

# Identity matrix + random noise
print("\n--- Adding Noise to Data ---")
signal = np.eye(3)
noise = np.random.randn(3, 3) * 0.1
noisy = signal + noise
print(f"Original signal:\n{signal.round(2)}")
print(f"Noise:\n{noise.round(3)}")
print(f"Noisy signal:\n{noisy.round(2)}")

# Random walk
print("\n--- Random Walk ---")
np.random.seed(42)
steps = np.random.choice([-1, 1], 20)
position = np.cumsum(steps)
print(f"Steps (first 10): {steps[:10]}")
print(f"Cumulative position: {position}")
print(f"Final position: {position[-1]}")

# ============================================================================
# 7. PROBABILITY CALCULATIONS
# ============================================================================

print("\n" + "=" * 60)
print("7. PROBABILITY CALCULATIONS")
print("=" * 60)

np.random.seed(42)

# Monte Carlo simulation - estimate π
print("\n--- Monte Carlo: Estimate π ---")
n_samples = 100000
x = np.random.uniform(-1, 1, n_samples)
y = np.random.uniform(-1, 1, n_samples)
distances = np.sqrt(x**2 + y**2)
inside = np.sum(distances <= 1)
pi_estimate = 4 * inside / n_samples
print(f"Samples: {n_samples}")
print(f"Estimated π: {pi_estimate:.4f}")
print(f"Actual π: {np.pi:.4f}")
print(f"Error: {abs(pi_estimate - np.pi):.4f}")

# Birthday paradox simulation
print("\n--- Birthday Paradox ---")
def birthday_paradox_simulation(people=23, trials=10000):
    matches = 0
    for _ in range(trials):
        birthdays = np.random.randint(1, 366, people)
        if len(np.unique(birthdays)) < len(birthdays):
            matches += 1
    return matches / trials

prob = birthday_paradox_simulation(23, 10000)
print(f"Probability of matching birthdays (23 people): {prob:.2%}")

# ============================================================================
# 8. ADVANCED SAMPLING
# ============================================================================

print("\n" + "=" * 60)
print("8. ADVANCED SAMPLING")
print("=" * 60)

# Train/Test split
print("\n--- Train/Test Split ---")
n_samples = 100
indices = np.arange(n_samples)
np.random.shuffle(indices)
split_point = int(0.8 * n_samples)
train_idx = indices[:split_point]
test_idx = indices[split_point:]
print(f"Total samples: {n_samples}")
print(f"Train: {len(train_idx)}, Test: {len(test_idx)}")

# Stratified sampling
print("\n--- Stratified Sampling ---")
classes = np.array([0]*30 + [1]*30 + [2]*40)
print(f"Class distribution: {np.unique(classes, return_counts=True)}")

# Sample 50% maintaining class distribution
samples_per_class = (classes == 0).sum() // 2
sampled = []
for c in np.unique(classes):
    indices = np.where(classes == c)[0]
    sampled.extend(np.random.choice(indices, samples_per_class, replace=False))
sampled_classes = classes[sampled]
print(f"Sampled: {np.unique(sampled_classes, return_counts=True)}")

# ============================================================================
# 9. PRACTICAL EXAMPLES
# ============================================================================

print("\n" + "=" * 60)
print("9. PRACTICAL EXAMPLES")
print("=" * 60)

# Example 1: Stock price simulation
print("\n--- Example 1: Stock Price Simulation ---")
np.random.seed(42)
initial_price = 100
n_days = 252
daily_returns = np.random.normal(0.0005, 0.02, n_days)
prices = initial_price * np.exp(np.cumsum(daily_returns))
print(f"Initial price: ${initial_price:.2f}")
print(f"After 252 days: ${prices[-1]:.2f}")
print(f"Max price: ${prices.max():.2f}")
print(f"Min price: {prices.min():.2f}")

# Example 2: Dice game simulation
print("\n--- Example 2: Dice Game Statistics ---")
np.random.seed(42)
rolls = np.random.randint(1, 7, 100000)
print(f"100,000 dice rolls:")
for i in range(1, 7):
    count = (rolls == i).sum()
    percentage = count / len(rolls) * 100
    print(f"  {i}: {count:5d} ({percentage:5.1f}%)")

# Example 3: Bootstrap sampling
print("\n--- Example 3: Bootstrap Sampling ---")
data = np.array([2, 3, 5, 7, 11, 13, 17, 19, 23, 29])
means = []
for _ in range(1000):
    sample = np.random.choice(data, size=len(data), replace=True)
    means.append(sample.mean())
means = np.array(means)
print(f"Original data: {data}")
print(f"Original mean: {data.mean():.2f}")
print(f"Bootstrap mean: {means.mean():.2f}")
print(f"Bootstrap std: {means.std():.2f}")
print(f"95% CI: [{np.percentile(means, 2.5):.2f}, {np.percentile(means, 97.5):.2f}]")

# Example 4: A/B Testing simulation
print("\n--- Example 4: A/B Testing ---")
np.random.seed(42)
control = np.random.binomial(n=1, p=0.1, size=1000)
treatment = np.random.binomial(n=1, p=0.12, size=1000)
print(f"Control conversion rate: {control.mean():.2%}")
print(f"Treatment conversion rate: {treatment.mean():.2%}")
print(f"Difference: {(treatment.mean() - control.mean()):.2%}")

# Example 5: Data augmentation
print("\n--- Example 5: Data Augmentation ---")
original_image = np.ones((5, 5)) * 128
print(f"Original image (5x5, value=128):")
print(original_image.astype(int))

augmented = original_image + np.random.normal(0, 10, (5, 5))
print(f"\nAugmented (add noise):")
print(augmented.astype(int))

# ============================================================================
# 10. SEEDING AND REPRODUCIBILITY
# ============================================================================

print("\n" + "=" * 60)
print("10. SEEDING AND REPRODUCIBILITY")
print("=" * 60)

print("\n--- Reproducibility Example ---")
print("Run 1:")
np.random.seed(123)
print(f"Random values: {np.random.rand(3).round(3)}")

print("\nRun 2 (same seed):")
np.random.seed(123)
print(f"Random values: {np.random.rand(3).round(3)}")

print("\nRun 3 (different seed):")
np.random.seed(456)
print(f"Random values: {np.random.rand(3).round(3)}")

print("""
KEY TAKEAWAYS:
- Always seed for reproducibility in research/production
- Use appropriate distributions for your problem
- Understanding probability is crucial for ML
- NumPy's random module is faster than Python's
- Random sampling is fundamental to machine learning
""")

print("\n" + "=" * 60)
print("✓ Module 2 Example 5 Completed!")
print("=" * 60)
