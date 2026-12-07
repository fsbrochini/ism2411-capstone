"""
ISM2411 Capstone — Small-Business Loan Portfolio Analysis
Author: Francisco Sanchez Brochini
Date:   December 6, 2026

Business Questions:
  1. Which industries default the most, and which ones actually make the bank money?
  2. Does a borrower's credit score predict default, and by how much?
  3. Does the interest rate the bank charges cover the extra risk on riskier loans?
  4. If the bank had set a minimum credit score, how much would it have earned?

AI Disclosure: Used AI to help debug and understand certain lines. 
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_finance.csv"
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

# Data quality issues I found before cleaning:
#   - Column names have spaces and capitals ("Loan Amount", "Credit Score")
#   - Application Date: 30 blanks, some typed as MM/DD/YYYY or "March 29 2025",
#     and junk like "TBD", "pending", "unknown", "00/00/0000", "2025-13-01"
#   - Loan Amount and Profit are stored as text with "$" and ","
#   - Profit is negative on every Default loan (the loss the bank took)
#   - Industry has wrong capitals, extra spaces, and two misspellings
#     ("Resturants", "Constrction")
#   - Region has 128 blanks, Credit Score has 91 blanks
#   - 40 exact duplicate rows (same Loan ID entered twice)
#   - Employees has 9999 in three rows, which is a placeholder, not a real business

# ── 2. CLEAN ──────────────────────────────────────────────────

# Standardize column names so they are easy to type in code
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

# Remove exact duplicates first
# Duplicate: This is where a loan has been listed twice and so its profit or
# loss has been doubled.
df = df.drop_duplicates()

# Parse application_date. format="mixed" reads the MM/DD/YYYY and
# "March 29 2025" versions; junk like "TBD" becomes NaT
df["application_date"] = pd.to_datetime(
    df["application_date"], format="mixed", errors="coerce"
)
# Keep rows with no date instead of dropping them
# No time reference: As my queries do not involve time, a loan's value,
# status and profit are unaffected by the absence of a date.
print("Loans with no usable date:", df["application_date"].isna().sum())

# Fix money columns: strip "$" and ",", convert to float
# The minus sign stays, so "-$84,596.43" becomes -84596.43
for col in ["loan_amount", "profit"]:
    df[col] = df[col].str.replace("$", "", regex=False)
    df[col] = df[col].str.replace(",", "", regex=False).astype(float)

# Negative profit is kept, not removed
# Negative profit: On this dataset this represents the bank's loss from a
# defaulted loan. Excluding it would therefore conceal key information.
print("Negative-profit loans by status:")
print(df[df["profit"] < 0]["loan_status"].value_counts())

# Remove impossible values that describe() reveals
# 9999 employees: This figure has been manually entered and is not
# representative of a small business. Zero employees is retained as a sole
# proprietor can indeed be a small business, despite having no staff.
df = df[df["employees"] != 9999]

# Fix industry typos: case and spaces first, then the misspellings
df["industry"] = df["industry"].str.strip().str.title()
print(df["industry"].value_counts())
df["industry"] = df["industry"].replace(
    {"Resturants": "Restaurants", "Constrction": "Construction"}
)

# Fill blank regions with "Unknown"
# Region: This is categorical data and so there is no mean value to impute.
# Excluding 128 loans would also mean deleting their profit and default
# information.
df["region"] = df["region"].fillna("Unknown")

# Fill blank credit scores with the median
# Less than 2% of credit scores are missing, and imputing using the median has a negligible
# impact on the overall data distribution. Furthermore, as noted below, this
# does not affect the credit score conclusion.
df["credit_score_missing"] = df["credit_score"].isna()
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
df["defaulted"] = (df["loan_status"] == "Default").astype(int)
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter
df["credit_band"] = pd.cut(
    df["credit_score"],
    bins=[0, 579, 619, 659, 699, 739, 779, 900],
    labels=["Under 580", "580-619", "620-659", "660-699",
            "700-739", "740-779", "780+"],
)
df["rate_band"] = pd.cut(
    df["interest_rate"],
    bins=[0, 7.99, 9.99, 11.99, 13.99, 20],
    labels=["Under 8%", "8-9.99%", "10-11.99%", "12-13.99%", "14%+"],
)

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())
total_lent = df["loan_amount"].sum()
total_profit = df["profit"].sum()
default_rate = df["defaulted"].mean()
print(f"\nTotal lent: ${total_lent:,.0f}")
print(f"Net profit: ${total_profit:,.0f}")
print(f"Overall default rate: {default_rate:.1%}")
print("\nProfit by loan status:")
print(df.groupby("loan_status")["profit"].agg(["count", "sum"]))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Which industries default the most, and which ones actually make the bank money?
ind = df.groupby("industry").agg(
    loans=("loan_id", "count"),
    default_rate=("defaulted", "mean"),
    net_profit=("profit", "sum"),
).sort_values("net_profit")
print("\nQ1: By industry")
print(ind)

colors = ["#c0392b" if p < 0 else "#27ae60" for p in ind["net_profit"]]
plt.figure(figsize=(9, 5))
plt.barh(ind.index, ind["net_profit"] / 1000, color=colors)
for i, (p, r) in enumerate(zip(ind["net_profit"], ind["default_rate"])):
    plt.text(p / 1000 if p >= 0 else 0, i, f"  {r:.0%} default  ",
             va="center", ha="left", fontsize=9)
plt.axvline(0, color="black", linewidth=0.8)
plt.title("Net Profit by Industry (labels show default rate)")
plt.xlabel("Net profit ($ thousands)")
plt.ylabel("Industry")
plt.tight_layout()
plt.savefig("charts/q1_profit_by_industry.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Restaurants had the highest default rate of 19.8% (against 10.4% for
# all industries) and were the most costly to the bank, causing a loss of
# $4.61M. In contrast, Technology, Professional Services and Healthcare all had
# default rates of ~5% and collectively generated profit of $5.07M.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Does a borrower's credit score predict default, and by how much?
credit = df.groupby("credit_band", observed=True).agg(
    loans=("loan_id", "count"),
    default_rate=("defaulted", "mean"),
    net_profit=("profit", "sum"),
)
print("\nQ2: By credit score band")
print(credit)
# Check: the result should hold without the median-filled scores
check = (df[~df["credit_score_missing"]]
         .groupby("credit_band", observed=True)["defaulted"].mean())
print("Same table without filled scores:")
print(check)

plt.figure(figsize=(9, 5))
plt.bar(credit.index.astype(str), credit["default_rate"] * 100, color="#2c7fb8")
for i, r in enumerate(credit["default_rate"]):
    plt.text(i, r * 100 + 0.5, f"{r:.0%}", ha="center", fontsize=9)
plt.title("Default Rate by Borrower Credit Score")
plt.xlabel("Credit score band")
plt.ylabel("Default rate (%)")
plt.tight_layout()
plt.savefig("charts/q2_default_by_credit_score.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Individuals with credit scores below 620 defaulted at around 26-27%.
# This compares with just 3% for those within the 740-779 range. Again, all
# credit bands below 700 were loss making. This remains the case when
# analyzing data without the imputed median values.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Does the interest rate the bank charges cover the extra risk on riskier loans?
# I compare profit per $100 lent in each rate band. If higher rates covered
# the risk, profit per $100 would stay positive as rates go up.
rate = df.groupby("rate_band", observed=True).agg(
    loans=("loan_id", "count"),
    default_rate=("defaulted", "mean"),
    lent=("loan_amount", "sum"),
    net_profit=("profit", "sum"),
)
rate["profit_per_100"] = rate["net_profit"] / rate["lent"] * 100
print("\nQ3: By interest rate band")
print(rate)

fig, ax1 = plt.subplots(figsize=(9, 5))
bar_colors = ["#c0392b" if p < 0 else "#27ae60" for p in rate["profit_per_100"]]
ax1.bar(rate.index.astype(str), rate["profit_per_100"], color=bar_colors)
ax1.axhline(0, color="black", linewidth=0.8)
ax1.set_xlabel("Interest rate charged")
ax1.set_ylabel(r"Net profit per \$100 lent (\$)")
ax2 = ax1.twinx()
ax2.plot(rate.index.astype(str), rate["default_rate"] * 100,
         color="#34495e", marker="o", linewidth=2)
ax2.set_ylabel("Default rate (%, line)")
ax2.grid(False)
plt.title("Higher Rates Do Not Cover the Higher Default Risk")
plt.tight_layout()
plt.savefig("charts/q3_rate_vs_profit.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: Loans with interest rates below 8% generated profits of $2.20 for
# every $100 loaned. However, loans with interest rates of 14% and above led to
# losses of $6.72 for every $100 as 33% of these defaulted. Therefore, although
# the bank does charge more interest for increased risk, this is still not high
# enough to adequately compensate.

# ── 8. BUSINESS QUESTION 4 ────────────────────────────────────
# If the bank had set a minimum credit score, how much would it have earned?
# For each cutoff I keep only the loans at or above it and add up their profit.
cutoffs = [0, 580, 620, 660, 700]
rows = []
for c in cutoffs:
    kept = df[df["credit_score"] >= c]
    rows.append({
        "min_score": "None" if c == 0 else str(c),
        "loans_kept": len(kept),
        "share_of_loans": len(kept) / len(df),
        "default_rate": kept["defaulted"].mean(),
        "net_profit": kept["profit"].sum(),
    })
policy = pd.DataFrame(rows).set_index("min_score")
print("\nQ4: What-if minimum credit score")
print(policy)

colors = ["#c0392b" if p < 0 else "#27ae60" for p in policy["net_profit"]]
plt.figure(figsize=(8, 5))
plt.bar(policy.index, policy["net_profit"] / 1e6, color=colors)
for i, (p, s) in enumerate(zip(policy["net_profit"], policy["share_of_loans"])):
    sign = "-" if p < 0 else ""
    plt.text(i, p / 1e6 + (0.1 if p >= 0 else -0.1),
             f"{sign}\\${abs(p) / 1e6:.2f}M\n({s:.0%} of loans)", ha="center",
             va="bottom" if p >= 0 else "top", fontsize=9)
plt.ylim(-2, 4.4)
plt.axhline(0, color="black", linewidth=0.8)
plt.title("Portfolio Net Profit Under Different Minimum Credit Scores")
plt.xlabel("Minimum credit score required")
plt.ylabel("Net profit ($ millions)")
plt.tight_layout()
plt.savefig("charts/q4_min_credit_score.png", dpi=150, bbox_inches="tight")
plt.show()
# Finding: As mentioned, the portfolio could have gone from a $1.14M loss
# into a $2.12M profit by setting a minimum credit score of 620. Furthermore,
# 90% of loans could still have been retained. A minimum of 660 would have
# created a $3.33M profit. However, raising this to 700 only generates an extra
# $0.25M profit but excludes over half of loans.

# ── 9. SAVE CLEAN DATA ────────────────────────────────────────
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")
