"""
Module 3: Example 4 - Time Series and Date Handling
==================================================
Master time series analysis and temporal data manipulation.
"""

import pandas as pd
import numpy as np

print("=" * 70)
print("MODULE 3: TIME SERIES AND DATE HANDLING")
print("=" * 70)

# ============================================================================
# 1. DATETIME BASICS
# ============================================================================

print("\n" + "=" * 70)
print("1. DATETIME BASICS")
print("=" * 70)

# Create datetime objects
print("\n--- Create Datetime Objects ---")
date1 = pd.Timestamp('2024-01-15')
print(f"Single timestamp: {date1}")

date2 = pd.to_datetime('2024/01/15')
print(f"Parsed datetime: {date2}")

date3 = pd.Timestamp(year=2024, month=1, day=15, hour=10, minute=30)
print(f"Constructed datetime: {date3}")

# Date ranges
print("\n--- Date Ranges ---")
dates = pd.date_range('2024-01-01', periods=5, freq='D')
print(f"Daily: {dates.tolist()}")

dates = pd.date_range('2024-01-01', periods=5, freq='W')
print(f"Weekly: {dates.tolist()}")

dates = pd.date_range('2024-01-01', periods=5, freq='MS')
print(f"Month Start: {dates.tolist()}")

dates = pd.date_range('2024-01-01', periods=5, freq='H')
print(f"Hourly: {dates.tolist()}")

# ============================================================================
# 2. TIME SERIES CREATION
# ============================================================================

print("\n" + "=" * 70)
print("2. TIME SERIES CREATION")
print("=" * 70)

# Simple time series
print("\n--- Simple Time Series ---")
dates = pd.date_range('2024-01-01', periods=7, freq='D')
values = np.random.randint(50, 150, 7)
ts = pd.Series(values, index=dates)
print(ts)

# Time series DataFrame
print("\n--- Time Series DataFrame ---")
dates = pd.date_range('2024-01-01', periods=5, freq='D')
df = pd.DataFrame({
    'Date': dates,
    'Price': [100, 102, 101, 103, 105],
    'Volume': [1000, 1100, 950, 1200, 1150]
})
df = df.set_index('Date')
print(df)

# ============================================================================
# 3. EXTRACTING DATE COMPONENTS
# ============================================================================

print("\n" + "=" * 70)
print("3. EXTRACTING DATE COMPONENTS")
print("=" * 70)

df = pd.DataFrame({
    'Date': pd.date_range('2024-01-15', periods=10),
    'Value': np.random.randint(10, 100, 10)
})

print("\n--- Original DataFrame ---")
print(df.head())

print("\n--- Extract Components ---")
df['Year'] = df['Date'].dt.year
df['Month'] = df['Date'].dt.month
df['Day'] = df['Date'].dt.day
df['DayOfWeek'] = df['Date'].dt.day_name()
df['WeekOfYear'] = df['Date'].dt.isocalendar().week
df['Quarter'] = df['Date'].dt.quarter
df['DayOfYear'] = df['Date'].dt.dayofyear

print(df[['Date', 'Year', 'Month', 'Day', 'DayOfWeek', 'Quarter']])

# ============================================================================
# 4. TIME SHIFTING
# ============================================================================

print("\n" + "=" * 70)
print("4. TIME SHIFTING")
print("=" * 70)

ts = pd.Series(
    [100, 102, 101, 103, 105, 107, 106],
    index=pd.date_range('2024-01-01', periods=7, freq='D')
)

print("\n--- Original Series ---")
print(ts)

print("\n--- Shift (Lead/Lag) ---")
print("Shift forward 1 period (lag):")
print(ts.shift(1))

print("\nShift backward 1 period (lead):")
print(ts.shift(-1))

print("\n--- Percentage Change ---")
print("Daily % change:")
pct_change = ts.pct_change() * 100
print(pct_change.round(2))

# ============================================================================
# 5. RESAMPLING
# ============================================================================

print("\n" + "=" * 70)
print("5. RESAMPLING")
print("=" * 70)

ts = pd.Series(
    np.random.randint(50, 150, 30),
    index=pd.date_range('2024-01-01', periods=30, freq='D')
)

print("\n--- Original (Daily) ---")
print("First 7 days:")
print(ts.head(7))

print("\n--- Resample to Weekly (Sum) ---")
weekly = ts.resample('W').sum()
print(weekly)

print("\n--- Resample to Weekly (Mean) ---")
weekly_mean = ts.resample('W').mean()
print(weekly_mean)

print("\n--- Multiple Aggregations ---")
weekly_multi = ts.resample('W').agg(['sum', 'mean', 'min', 'max'])
print(weekly_multi)

# ============================================================================
# 6. ROLLING WINDOWS
# ============================================================================

print("\n" + "=" * 70)
print("6. ROLLING WINDOWS")
print("=" * 70)

prices = pd.Series(
    [100, 102, 101, 103, 105, 107, 106, 108, 110, 109],
    index=pd.date_range('2024-01-01', periods=10, freq='D')
)

print("\n--- Price Series ---")
print(prices)

print("\n--- 3-Day Moving Average ---")
ma3 = prices.rolling(window=3).mean()
print(ma3.round(2))

print("\n--- 3-Day Min/Max ---")
min_val = prices.rolling(window=3).min()
max_val = prices.rolling(window=3).max()
print(f"Min:\n{min_val}")
print(f"Max:\n{max_val}")

print("\n--- Expanding Window (Cumulative) ---")
cumsum = prices.expanding().sum()
print(cumsum)

# ============================================================================
# 7. TIME-BASED INDEXING
# ============================================================================

print("\n" + "=" * 70)
print("7. TIME-BASED INDEXING")
print("=" * 70)

df = pd.DataFrame({
    'Price': [100, 102, 101, 103, 105, 107, 106, 108, 110, 109],
    'Volume': [1000, 1100, 950, 1200, 1150, 1300, 1250, 1400, 1450, 1350]
}, index=pd.date_range('2024-01-01', periods=10, freq='D'))

print("\n--- Time Series DataFrame ---")
print(df)

print("\n--- Access by Date ---")
print(f"January 3rd: {df.loc['2024-01-03']['Price']}")

print("\n--- Access by Date Range ---")
print("First 3 days:")
print(df.loc['2024-01-01':'2024-01-03'])

print("\n--- Access by Year-Month ---")
jan_data = df.loc['2024-01']
print("January data:")
print(jan_data)

# ============================================================================
# 8. LAG AND LEAD
# ============================================================================

print("\n" + "=" * 70)
print("8. LAG AND LEAD")
print("=" * 70)

df = pd.DataFrame({
    'Price': [100, 102, 101, 103, 105, 107, 106, 108, 110, 109]
}, index=pd.date_range('2024-01-01', periods=10, freq='D'))

print("\n--- Original Price ---")
print(df)

print("\n--- Add Lag Features ---")
df['Price_Lag1'] = df['Price'].shift(1)
df['Price_Lag2'] = df['Price'].shift(2)
print(df)

print("\n--- Price Difference ---")
df['Price_Diff'] = df['Price'] - df['Price_Lag1']
print(df[['Price', 'Price_Lag1', 'Price_Diff']])

# ============================================================================
# 9. WORKING WITH TIMEZONES
# ============================================================================

print("\n" + "=" * 70)
print("9. WORKING WITH TIMEZONES")
print("=" * 70)

# Create timezone-aware datetime
print("\n--- Timezone-Aware DateTime ---")
dates_utc = pd.date_range('2024-01-01', periods=3, freq='D', tz='UTC')
print(f"UTC: {dates_utc}")

dates_est = dates_utc.tz_convert('US/Eastern')
print(f"US/Eastern: {dates_est}")

# Series with timezone
ts = pd.Series([100, 102, 101], index=dates_utc)
print(f"\nSeries (UTC):\n{ts}")

print("\n--- Convert Timezone ---")
ts_est = ts.index.tz_convert('US/Eastern')
print(f"Converted to US/Eastern:\n{ts_est}")

# ============================================================================
# 10. PRACTICAL EXAMPLES
# ============================================================================

print("\n" + "=" * 70)
print("10. PRACTICAL EXAMPLES")
print("=" * 70)

# Example 1: Stock price analysis
print("\n--- Example 1: Stock Price Analysis ---")
np.random.seed(42)
dates = pd.date_range('2024-01-01', periods=30, freq='D')
prices = 100 * np.exp(np.cumsum(np.random.normal(0.001, 0.02, 30)))
df_stock = pd.DataFrame({'Price': prices}, index=dates)

df_stock['MA5'] = df_stock['Price'].rolling(5).mean()
df_stock['MA20'] = df_stock['Price'].rolling(20).mean()
df_stock['Daily_Return'] = df_stock['Price'].pct_change() * 100

print(df_stock.tail(10).round(2))

# Example 2: Daily aggregation
print("\n--- Example 2: Hourly to Daily Aggregation ---")
hourly = pd.Series(
    np.random.randint(100, 200, 72),
    index=pd.date_range('2024-01-01', periods=72, freq='H')
)
print("First 10 hours:")
print(hourly.head(10))

daily = hourly.resample('D').agg(['sum', 'mean', 'min', 'max'])
print("\nDaily aggregation:")
print(daily)

# Example 3: Month-over-month growth
print("\n--- Example 3: Month-over-Month Growth ---")
monthly_sales = pd.Series(
    [1000, 1100, 1050, 1200, 1150, 1300],
    index=pd.date_range('2024-01-01', periods=6, freq='MS')
)
print("Monthly Sales:")
print(monthly_sales)

mom_growth = monthly_sales.pct_change() * 100
print("\nMonth-over-Month Growth (%):")
print(mom_growth.round(2))

# Example 4: Seasonal patterns
print("\n--- Example 4: Detecting Seasonal Patterns ---")
dates = pd.date_range('2024-01-01', periods=365, freq='D')
# Simulate seasonal pattern
trend = np.linspace(100, 120, 365)
seasonal = 10 * np.sin(2 * np.pi * np.arange(365) / 365)
noise = np.random.normal(0, 2, 365)
values = trend + seasonal + noise

df_seasonal = pd.DataFrame({'Value': values}, index=dates)
df_seasonal['DayOfYear'] = df_seasonal.index.dayofyear
df_seasonal['Month'] = df_seasonal.index.month

monthly_avg = df_seasonal.groupby('Month')['Value'].mean()
print("Average value by month:")
print(monthly_avg.round(2))

print("\n" + "=" * 70)
print("✓ Module 3 Example 4 Completed!")
print("=" * 70)
