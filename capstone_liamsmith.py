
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

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())

# ── 2. CLEAN ──────────────────────────────────────────────────

# Standardize column names
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential identifiers
# Reason: application_date is essential for time-based analysis
df = df.dropna(subset=["application_date"])

# Parse application_date — coerce bad dates to NaT
# format="mixed" reads each date in its own format (for example: 2025-01-01 and 03/14/2025),
# so only actual junk entries become NaT
df["application_date"] = pd.to_datetime(df["application_date"], format="mixed", errors="coerce")
print("Dates that became NaT:", df["application_date"].isna().sum())

# Drop rows whose date could not be read (NaT)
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

# Keep negative profit values
# Reason: negative profit is money lost on defaulted loans, so it is a real value that should be kept for analyses

# Remove impossible values that describe() reveals
# Reason: 9,999 employees is a placeholder, not a real value, so it should be removed to avoid skewing analyses
df = df[df["employees"] != 9999]

# Keep businesses reporting 0 employees
# Reason: many small businesses are owner-operated with no paid staff, so 0 employees can be a real loan

# Fill missing credit_score with median
# Reason:# Reason: only 91 rows (about 2% of all rows) are missing, and the median is a typical score that isn't pulled by extreme values. The loans stay in credit score analyses. 
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Fill missing region with "Unknown"
# Reason: region cannot be guessed, so labeling it "Unknown" keeps those loans visible as their own group in region breakdowns
df["region"] = df["region"].fillna("Unknown")

# Remove duplicates
# Reason: exact duplicate rows would count the same loan twice and inflate totals
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────

# ── 4. DESCRIPTIVE SUMMARY ────────────────────────────────────

print("\nDescriptive stats (clean):")
print(df.describe())
print("\nProfit by region:")
print(df.groupby("region")["profit"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")