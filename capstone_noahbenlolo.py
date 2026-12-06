"""
ISM2411 Capstone — IT Help Desk Tickets Analysis
Author: Noah Benlolo
Date:   12/6/2026

Business Questions:
  1. Which ticket categories break most often?
  2. Does the speed to resolve a ticket affect the customer's satisfaction rating?
  3. What is the cost of slow service?

AI Disclosure: I used AI to help formulate syntax when I was 
confused. I also asked AI to help brainstorm questions from there I figured out which questions to ask.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
pd.set_option("display.max_columns", None)
os.makedirs("charts", exist_ok=True)   # create charts/ if it does not exist (GitHub does not save empty folders)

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
print(df["Opened Date"].value_counts().tail(60)) # shows the 60 rarest date values: this is where oddly formatted or junk dates hide

# Data quality issues that I saw:
# 1. Column names: Have spaces and capital letters, which can be harder to type when coding.
# 2. Dates: Some dates within the data are left blank, in different formats,or are dates that cannot exist.
# 3. Money as text: Some of the money is written as a string instead of a number, so Python is not able to do the math on it.
# 4. Negative amounts: Some Billed Amounts have a negative sign in front of them.
# 5. Category typos: many different spellings of the 8 categories, wrong capitals, extra spaces.
# 6. Blank cells: there are many blank cells in the data. There are 27 Blank dates, 120 blank channels, and 702 blank satisfaction. 
# 7. Duplicates: there are 40 duplicate rows in the data.
# 8. Impossible values: Confusing values, such as 9999, that are used as placeholders, but are not real values.

# ── 2. CLEAN ──────────────────────────────────────────────────
# Document every decision with a comment explaining WHY.

# Standardize column names: lowercase with underscores instead of spaces
# Reason: names like "Opened Date" are easy to mistype; "opened_date" is simpler and consistent to code with.
df.columns = df.columns.str.lower().str.replace(" ", "_")
print(df.columns)

# I took out dropping rows with missing or bad dates, and I want to keep them instead.
# I am making this choice because my questions are about resolution time, satisfaction, and billed amount.
# Which can still work with these rows, deleting them would be a waste of data.

# Parse opened_date — This converts text into real dates
# I used the "mixed" format because the data has multiple formats, and I want to keep as many rows as possible.
# The errors="coerce" argument will turn any unparseable dates into NaT (Not a Time) = blanks, which I can then filter out or fill in later if needed.
df["opened_date"] = pd.to_datetime(df["opened_date"], format="mixed", errors="coerce")

print("Unreadable dates:", df["opened_date"].isna().sum())

# Fix billed_amount: strip "$" and ",", convert to float
df["billed_amount"] = df["billed_amount"].str.replace("$", "", regex=False)
df["billed_amount"] = df["billed_amount"].str.replace(",", "", regex=False).astype(float)
print(df["billed_amount"].describe())
# I remove "$" and "," and convert the text to a number. Because,
# the billed amount is a number, and I wanted to be able to do the math on it,
# instead of it rendering as a string.

# I am keeping the Negative billed_amounts because they are credits
# A negative amount is a credit refunded to the client so when a ticket 
# took too long, that is the cost of the slow service, them getting their credit back.
# So deleting these rows would erase the answer.
# Instead I flag them in a new True/False column called "is_credit" so I can count and total them later.
df["is_credit"] = df["billed_amount"] < 0
print("Credit (negative) tickets:", df["is_credit"].sum())

# Remove impossible values that describe() reveals
# Reason: A resolution time of 9999 hours is not realistic, more than a whole year for a simple task. It is a placeholder
# that someone typed, not a real ticket. This means that leaving it in would make the average resolution time way too
# high and not accurately reflect the data when answering my questions. So I am removing these impossible values.
# I also removed the 0-hour resolution times. A 0 could be a real quick fix or a missing entry,
# and I can't tell which, so keeping them could pull the speed and satisfaction results the wrong way.
before = len(df)
df = df[(df["resolution_hours"] != 9999) & (df["resolution_hours"] > 0)]
print("Rows removed for impossible hours:", before - len(df))

# Blank satisfaction scores are left blank
# This is because a blank means the client did not answer the survey.
# Filling in the blanks with the median would make up a rating and ruin the truth of my data
# for the speed vs satisfaction question. Pandas skips the blanks when averaging, 
# so only the real survey answers will be used.
print("Blank satisfaction scores kept:", df["satisfaction"].isna().sum())

# Blank channels are filled with "Unknown" instead of deleting the rows.
# Reason: channel is not part of my questions, so these tickets are still useful for everything else.
df["channel"] = df["channel"].fillna("Unknown")
print("Blank channels left:", df["channel"].isna().sum())


# To fix the category typos: capitals and extra spaces are fixed first, then the misspellings
# Because the category was typed many different ways such as "PASSWORD RESET" ,or "Password reset", or "  Software", or "Netwrok". 
# So pandas counted each spelling as a separate category. This merges every spelling into one of the 8 real categories.
df["category"] = df["category"].str.strip().str.title()
print(df["category"].value_counts())   # shows what is left to fix
df["category"] = df["category"].replace(
    {"Netwrok": "Network", "Hard Ware": "Hardware"}
)
print(df["category"].value_counts())

# Remove the exact duplicate rows
# This makes the data more accurate when we are graphing,
# because counting the same ticket twice can skew the results.
before = len(df)
df = df.drop_duplicates()
print("Duplicate rows removed:", before - len(df))
print("Clean shape:", df.shape)

# ── 3. DERIVED COLUMNS ────────────────────────────────────────
# Revenue: what we billed, not counting the refunds, so the negatives become zeros
# We do this because I want the total billed (Section 4) to be kept separate from the refunds
df["revenue"] = df["billed_amount"].clip(lower=0)

# The credit amount is the refund as a positive number (a -$147 bill becomes a $147 credit)
# The reason for this is so I can total how much slow service cost in Q3
df["credit_amount"] = (-df["billed_amount"]).clip(lower=0)

# This puts the resolution time into ranges so we can categorize the data
# I do this so I can compare the average satisfaction for fast versus the slow tickets
df["speed_group"] = pd.cut(
    df["resolution_hours"],
    bins=[0, 4, 8, 24, 48, 1000],
    labels=["Under 4h", "4-8h", "8-24h", "1-2 days", "Over 2 days"],
)

print(df[["billed_amount", "revenue", "credit_amount", "resolution_hours", "speed_group"]].head(10))

# ── 4. DESCRIPTIVE SUMMARY ───────────────────────────────────
print("\nDescriptive stats (clean):")
print(df.describe())

print("\nTickets by priority:")
print(df["priority"].value_counts())

print("\nTotal billed: $", round(df["revenue"].sum(),2 ))
print("Total refunded as credits: $", round(df["credit_amount"].sum(), 2))

# ── 5. BUSINESS QUESTION 1 ────────────────────────────────────
# Q1: Which ticket categories break most often?
# Analysis code:
q1 = df.groupby("category"). agg (
    tickets = ("ticket_id", "count"),
)
q1["ticket_pct"] = q1["tickets"] / q1["tickets"].sum() * 100
q1 = q1.sort_values("tickets", ascending = False)
print("\nQ1: Tickets by category")
print(q1.round(1))

# Chart: number of tickets per category
plt.figure(figsize = (9,5))
plt.barh(q1.index, q1["tickets"], color = "#257de0")
plt.gca().invert_yaxis() # puts the biggest bar on top
plt.title("Ticket Categories that Break Most Often")
plt.xlabel("Number of Tickets")
plt.ylabel("Ticket Category")
plt.tight_layout()
plt.savefig("charts/q1_tickets_by_category.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Password Reset broke the most often with 920 tickets, which is 18.6% of all tickets,
# followed by Software with 873 tickets (17.7% of all tickets), while Security tickets broke least at
# 332 tickets, which is about 6.7%.

# ── 6. BUSINESS QUESTION 2 ────────────────────────────────────
# Q2: Does the speed to resolve a ticket affect the customer's satisfaction rating?
# Analysis code: average satisfaction for each speed group (blank surveys are skipped by mean)
q2 = df.groupby("speed_group", observed=True).agg(
    avg_satisfaction = ("satisfaction", "mean"),   # average rating in each speed group
    survey_answers = ("satisfaction", "count"),    # how many real ratings that average is based on
)
print("\nQ2: Average satisfaction by resolution speed")
print(q2.round(2))

# Chart: average satisfaction for each speed group, fastest on the left
plt.figure(figsize = (9,5))
plt.bar(q2.index.astype(str), q2["avg_satisfaction"], color = "#257de0")
plt.title("Customer Satisfaction depending on Ticket Resolution Time")
plt.xlabel("Time to Resolve the Ticket")
plt.ylabel("Average Satisfaction Rating (1-5)")
plt.ylim(0, 5)
plt.tight_layout()
plt.savefig("charts/q2_satisfaction_by_speed.png", dpi=150, bbox_inches="tight")
plt.show()

# Finding: Tickets that were resolved in under 4 hours averaged a satisfaction of 4.59 out of 5,
# while tickets that took over 2 days averaged a satisfaction of only 1.67 out of 5,
# which is about 64% lower than getting a faster resolution time.

# ── 7. BUSINESS QUESTION 3 ────────────────────────────────────
# Q3: What is the cost of slow service?
# Analysis code: total SLA credits (refunds) for each category
q3 = df.groupby("category").agg(
    total_credits=("credit_amount", "sum"), 
)
q3["credit_pct"] = q3["total_credits"] / q3["total_credits"].sum() * 100
q3 = q3.sort_values("total_credits", ascending = False)
print("\nQ3: SLA credits refunded by category")
print(q3.round(2))

# Chart: total credits refunded per category
plt.figure(figsize = (9,5))
plt.barh(q3.index, q3["total_credits"], color = "#257de0")
plt.gca().invert_yaxis() # puts the biggest bar on top
plt.title("Cost of Slow Service, Credits Refunded by Category")
plt.xlabel("Total Credits Refunded ($)")
plt.ylabel("Ticket Category")
plt.tight_layout()
plt.savefig("charts/q3_credits_by_category.png", dpi = 150, bbox_inches = "tight")
plt.show()

# Finding: The cost of slow service was mainly due to Network and Security, out of $111,762 in credits refunded to clients.
# Network cost $37,704 (33.7%) and Security cost $37,458 (33.5%), together driving 67.3% of the cost,
# versus $0 for Password Reset, even though Password Reset had the most tickets in Q1.

# ── 8. SAVE CLEAN DATA ────────────────────────────────────────
# Save the cleaned data so it can be used later without re-running all the cleaning steps
df.to_csv("data/clean_data.csv", index=False)
print("\nCapstone complete. Clean data saved to data/clean_data.csv")