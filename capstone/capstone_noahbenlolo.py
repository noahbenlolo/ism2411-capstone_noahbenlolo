"""
ISM2411 Capstone — IT Help Desk Tickets Analysis
Author: Noah Benlolo
Date:   6/12/2026

Business Questions:
  1. What breaks the most IT Help Desk tickets down by category?
  2. Does speed affect the customers satisfication rating?
  3. What does slow service cost?

AI Disclosure: [What, if anything, you used AI for]
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
pd.set_option("display.max_columns", None)

# ── 1. LOAD ───────────────────────────────────────────────────
DATA_FILE = "data/capstone_it_helpdesk.csv"   # ← your dataset's file
df = pd.read_csv(DATA_FILE)
print("Raw shape:", df.shape)
print(df.head())
df.info()
print(df.isnull().sum())
print(df.describe())

print(df["Category"].value_counts()) #typos and actual duplications show up as near duplicates 
print("Duplicate rows:", df.duplicated().sum())
print(df["Opened Date"].value_counts().tail(60)) # shows the 20 rarest date values: this is where oddly formatted or junk dates hide

# Data quality issues that I saw:
# 1. Column names: Have spaces and capital letters, which can be harder to type when coding.
# 2. Dates: Some dates within the data are left blank, in different formats,or are dates that cannot exist.
# 3. Money as text: Some of the money is written as a string isntead of an integrer making python not able to do the math on it.
# 4. Negative amounts: Some Billed Amounts have a negative sign in front of them.
# 5. category typos: many different spellings, of 8 categories, wrong capitals, extra spaces.
# 6. Blank cells: there are many blank cells in the data.
# 7. Duplicates: there are 40 duplicate rows in the data.
# 8. Imposssible values: Confusing values, such as 9999, that are used as placeholders, but are not real values.
# # ── 2. CLEAN ──────────────────────────────────────────────────
# # Document every decision with a comment explaining WHY.

# # Standardize column names
# df.columns = df.columns.str.lower().str.replace(" ", "_")

# # Drop rows missing essential identifiers
# # Reason: cannot attribute revenue without an order date
# df = df.dropna(subset=["order_date"])

# # Parse order_date — coerce bad dates to NaT
# df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

# # Fix unit_price: strip "$" and ",", convert to float
# df["unit_price"] = df["unit_price"].str.replace("$", "", regex=False)
# df["unit_price"] = df["unit_price"].str.replace(",", "", regex=False).astype(float)

# # Exclude returns (negative unit_price)
# # Reason: question focuses on forward sales; returns analyzed separately
# df = df[df["unit_price"] >= 0]

# # Remove impossible values that describe() reveals
# # Reason: a quantity of 9999 is a placeholder someone typed, not a real order
# df = df[df["quantity_sold"] != 9999]

# # Fill missing quantity_sold with median (low %, aggregate impact minimal)
# df["quantity_sold"] = df["quantity_sold"].fillna(df["quantity_sold"].median())

# # Fix category typos: case and spaces first, then the misspellings
# # that value_counts() shows
# df["product_category"] = df["product_category"].str.strip().str.title()
# df["product_category"] = df["product_category"].replace(
#     {"Electronix": "Electronics", "Furnitu Re": "Furniture"}
# )

# # Remove duplicates
# df = df.drop_duplicates()
# print("Clean shape:", df.shape)

# # ── 3. DERIVED COLUMNS ────────────────────────────────────────
# df["revenue"] = df["unit_price"] * df["quantity_sold"]
# df["month"] = df["order_date"].dt.month
# df["quarter"] = df["order_date"].dt.quarter

# # ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
# print("\nDescriptive stats (clean):")
# print(df.describe())
# print("\nRevenue by region:")
# print(df.groupby("region")["revenue"].sum().sort_values(ascending=False))

# # ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# # [State your question in a comment]
# # [Your analysis code here]
# # [Your chart code here — with title, axis labels, savefig, show]
# # [Write a one-sentence finding in a comment]

# # ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# # [State your question]
# # [Analysis + chart]

# # ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# # [State your question]
# # [Analysis + chart]

# # ── 8. SAVE CLEAN DATA ────────────────────────────────────────
# df.to_csv("data/clean_data.csv", index=False)
# print("\nCapstone complete. Clean data saved to data/clean_data.csv")