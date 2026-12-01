
# ISM2411 Capstone — Small-Business Loan Portfolio Analysis
# Author: Liam Smith
# Date: December 6, 2026 

# Business Questions:
#   1. [Your question 1]
#   2. [Your question 2]
#   3. [Your question 3]

# AI Disclosure: [What, if anything, you used AI for]

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Set display options for pandas
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# 1. LOAD
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# 2. CLEAN
# Document every decision with a comment explaining WHY.

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers
# Reason: application_date is essential for time-based analysis
df = df.dropna(subset=["application_date"])

# Parse application_date — coerce bad dates to NaT
# format="mixed" reads each date in its own format (e.g. 2025-01-01 and 03/14/2025),
# so only true junk entries become NaT
df["application_date"] = pd.to_datetime(df["application_date"], format="mixed", errors="coerce")
print("Dates that became NaT:", df["application_date"].isna().sum())

# Drop rows whose date couldn't be read (NaT)
# Reason: application_date is essential for time-based analysis
df = df.dropna(subset=["application_date"])

# Fix loan_amount: strip "$" and ",", convert to float
df["loan_amount"] = df["loan_amount"].str.replace("$", "", regex=False)
df["loan_amount"] = df["loan_amount"].str.replace(",", "", regex=False).astype(float)

# Fix profit: strip "$" and ",", convert to float
df["profit"] = df["profit"].str.replace("$", "", regex=False)
df["profit"] = df["profit"].str.replace(",", "", regex=False).astype(float)

# Fix industry typos: case and spaces first, then the misspellings
# that value_counts() shows
df["industry"] = df["industry"].str.strip().str.title()
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)
print(df["industry"].value_counts())

# 3. DERIVED COLUMNS

# 4. DESCRIPTIVE SUMMARY

# 5. BUSINESS QUESTION 1

# 6. BUSINESS QUESTION 2

# 7. BUSINESS QUESTION 3

# 8. SAVE CLEAN DATA
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")