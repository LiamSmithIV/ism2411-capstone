
# ISM2411 Capstone — Small-Business Loan Portfolio Analysis
# Author: Liam Smith
# Date: December 6, 2026 

# Business Questions:
#   1. How does the default rate change as credit scores fall?
#   2. Which industries make the bank money, and which lose it?
#   3. Do riskier borrowers pay enough extra interest to cover the losses?

# AI Disclosure: I used Claude (Anthropic) to help write and debug the pandas/matplotlib code,
# draft the cleaning-step comments, and draft the finding comments. I reviewed and edited all of it.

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
# Reason: only 91 rows (about 2% of all rows) are missing, and the median is a typical score that isn't pulled by extreme values. The loans stay in credit score analyses.
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Fill missing region with "Unknown"
# Reason: region cannot be guessed, so labeling it "Unknown" keeps those loans visible as their own group in region breakdowns
df["region"] = df["region"].fillna("Unknown")

# Remove duplicates
# Reason: exact duplicate rows would count the same loan twice and inflate totals
df = df.drop_duplicates()
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────

# Flag defaulted loans: 1 = Default, 0 = any other status
# Reason: the average of a 0/1 column is the default rate for any group
df["is_default"] = (df["loan_status"] == "Default").astype(int)

# Group credit scores into bands
# Reason: comparing groups of borrowers is clearer than comparing every individual score
credit_bins = [0, 599, 649, 699, 749, 850]
credit_labels = ["Under 600", "600-649", "650-699", "700-749", "750+"]
df["credit_band"] = pd.cut(df["credit_score"], bins=credit_bins, labels=credit_labels)

# ── 4. DESCRIPTIVE SUMMARY ────────────────────────────────────

print("\nDescriptive stats (clean):")
print(df.describe())
print("\nProfit by region:")
print(df.groupby("region")["profit"].sum().sort_values(ascending=False))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Question: How does the default rate change as credit scores fall?

default_by_band = df.groupby("credit_band", observed=True)["is_default"].mean() * 100
print("\nDefault rate by credit band (%):")
print(default_by_band.round(1))

fig, ax = plt.subplots(figsize=(8, 5))
ax.bar(default_by_band.index.astype(str), default_by_band.values, color="firebrick")
ax.set_title("Default Rate by Credit Score Band")
ax.set_xlabel("Credit Score Band")
ax.set_ylabel("Default Rate (%)")
plt.tight_layout()
plt.savefig("charts/q1_default_rate_by_credit_band.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"Q1: {default_by_band.iloc[0]:.1f}% of 'Under 600' loans defaulted vs "
      f"{default_by_band.iloc[-1]:.1f}% of '750+' loans.")
# Finding: Default risk climbs steadily as credit scores fall: 27.9% of borrowers under 600 defaulted,
# about 8.5x the 3.3% default rate for borrowers at 750+, so credit score is a strong predictor of default.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Question: Which industries make the bank money, and which lose it?

profit_by_industry = df.groupby("industry")["profit"].sum().sort_values()
print("\nTotal profit by industry ($):")
print(profit_by_industry.round(2))

bar_colors = ["firebrick" if p < 0 else "seagreen" for p in profit_by_industry.values]
fig, ax = plt.subplots(figsize=(9, 5))
ax.barh(profit_by_industry.index, profit_by_industry.values, color=bar_colors)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("Total Profit by Industry (red = net loss)")
ax.set_xlabel("Total Profit ($)")
ax.set_ylabel("Industry")
plt.tight_layout()
plt.savefig("charts/q2_profit_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()

print(f"Q2: Most profitable industry: {profit_by_industry.index[-1]} (${profit_by_industry.iloc[-1]:,.2f}); "
      f"least profitable: {profit_by_industry.index[0]} (${profit_by_industry.iloc[0]:,.2f}).")
# Finding: Four of eight industries lose money. Restaurants lost $4.56M, far more than any other industry,
# and that loss nearly wipes out the combined profit of Technology ($1.92M), Professional Services ($1.65M),
# and Healthcare ($1.38M), leaving the portfolio down about $1.24M overall.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Question: Do riskier borrowers pay enough extra interest to cover the losses?

band_summary = df.groupby("credit_band", observed=True).agg(
    avg_interest_rate=("interest_rate", "mean"),
    avg_profit_per_loan=("profit", "mean")
)
print("\nInterest rate and profit per loan by credit band:")
print(band_summary.round(2))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
ax1.bar(band_summary.index.astype(str), band_summary["avg_interest_rate"], color="steelblue")
ax1.set_title("Average Interest Rate by Credit Band")
ax1.set_xlabel("Credit Score Band")
ax1.set_ylabel("Average Interest Rate (%)")

profit_colors = ["firebrick" if p < 0 else "seagreen" for p in band_summary["avg_profit_per_loan"]]
ax2.bar(band_summary.index.astype(str), band_summary["avg_profit_per_loan"], color=profit_colors)
ax2.axhline(0, color="black", linewidth=0.8)
ax2.set_title("Average Profit per Loan by Credit Band")
ax2.set_xlabel("Credit Score Band")
ax2.set_ylabel("Average Profit per Loan ($)")
plt.tight_layout()
plt.savefig("charts/q3_rate_vs_profit_by_credit_band.png", dpi=150, bbox_inches="tight")
plt.show()

riskiest = band_summary.iloc[0]
safest = band_summary.iloc[-1]
print(f"Q3: 'Under 600' borrowers pay {riskiest['avg_interest_rate']:.2f}% on average and earn the bank "
      f"${riskiest['avg_profit_per_loan']:,.2f} per loan; '750+' borrowers pay {safest['avg_interest_rate']:.2f}% "
      f"and earn ${safest['avg_profit_per_loan']:,.2f} per loan.")
# Finding: No. Borrowers under 600 pay about 14.4% interest, double the 7.2% paid at 750+, but the bank
# still loses $5,866.75 per loan on them; every band below 700 loses money, so higher rates are not
# covering the default losses and the bank should tighten approvals or raise pricing for sub-700 borrowers.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")