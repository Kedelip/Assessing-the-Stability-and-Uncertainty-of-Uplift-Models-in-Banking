# Overview of the raw bank transaction file: prints only aggregate statistics,
# never individual customer rows.
# Usage: set PATH below and run the script (or paste it into a Jupyter cell).
# Takes 2-4 minutes and needs about 4-6 GB of free RAM.

import os
import time
import pandas as pd

PATH = r"C:\path\to\transactions.csv"   # path to the raw CSV file
# the report is saved to the Desktop (regular and OneDrive locations are checked)
_home = os.path.expanduser("~")
for _d in ["Desktop", "OneDrive/Desktop", "OneDrive/Рабочий стол", "Рабочий стол"]:
    if os.path.isdir(os.path.join(_home, _d)):
        DESKTOP = os.path.join(_home, _d)
        break
else:
    DESKTOP = _home
REPORT = os.path.join(DESKTOP, "data_report.txt")

pd.set_option("display.width", 200)
pd.set_option("display.max_rows", 300)
pd.set_option("display.max_columns", 50)

lines = []


def log(*args):
    """Print a line and keep it for the report file."""
    text = " ".join(str(a) for a in args)
    print(text)
    lines.append(text)


def section(title):
    log("\n" + "=" * 60)
    log(title)
    log("=" * 60)


Q = [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
t0 = time.time()

# ---------------------------------------------------------------
section("0. Loading")
log("pandas", pd.__version__)

# group and value are read as categories: this cuts memory use several times
df = pd.read_csv(
    PATH,
    dtype={"client": "int64", "card": "int64", "amt": "float64",
           "mcc": "int32", "group": "category", "value": "category"},
)
log("Rows:", len(df), "| columns:", df.shape[1])
log("Raw date examples:", df["date"].head(5).tolist())

# parse dates; if the format is day.month.year, retry with dayfirst=True
raw_dates = df["date"]
df["date"] = pd.to_datetime(raw_dates, errors="coerce")
if df["date"].isna().mean() > 0.5:
    df["date"] = pd.to_datetime(raw_dates, errors="coerce", dayfirst=True)
del raw_dates
log("Unparsed dates:", int(df["date"].isna().sum()))
log("Memory used by the table, GB:", round(df.memory_usage(deep=True).sum() / 1024**3, 2))

# ---------------------------------------------------------------
section("1. Types, missing values, duplicates")
log(df.dtypes.to_string())
log("\nMissing values per column:\n" + df.isna().sum().to_string())
log("\nFully identical rows:", int(df.duplicated().sum()))

# ---------------------------------------------------------------
section("2. Dates")
log("First date:", df["date"].min(), "| last date:", df["date"].max())
has_time = (df["date"] != df["date"].dt.normalize()).mean()
log("Share of records with a time component (not midnight):", round(float(has_time), 4))
log("\nRows per year:\n" + df["date"].dt.year.value_counts().sort_index().to_string())

df["ym"] = df["date"].dt.to_period("M")
monthly = df.groupby("ym").agg(
    tx=("amt", "size"), clients=("client", "nunique"), amt_mln=("amt", "sum"))
monthly["amt_mln"] = (monthly["amt_mln"] / 1e6).round(2)
log("\nPer month: transactions, active customers, amount in millions:\n" + monthly.to_string())

# ---------------------------------------------------------------
section("3. Customers and cards")
log("Unique customers:", df["client"].nunique())
log("Unique cards:", df["card"].nunique())

cards_per_client = df.groupby("client")["card"].nunique()
log("\nCards per customer:\n" + cards_per_client.describe().round(2).to_string())
clients_per_card = df.groupby("card")["client"].nunique()
log("\nCards shared by several customers:", int((clients_per_card > 1).sum()))

tx_per_client = df.groupby("client").size()
log("\nTransactions per customer:\n" + tx_per_client.describe(percentiles=Q).round(1).to_string())

span = df.groupby("client")["date"].agg(["min", "max"])
span_days = (span["max"] - span["min"]).dt.days
log("\nLength of customer history, days:\n" + span_days.describe(percentiles=Q).round(1).to_string())
log("\nYear of first transaction:\n" + span["min"].dt.year.value_counts().sort_index().to_string())
log("\nYear of last transaction:\n" + span["max"].dt.year.value_counts().sort_index().to_string())

months_active = df.groupby("client")["ym"].nunique()
log("\nMonths with at least one purchase per customer:\n"
    + months_active.describe(percentiles=Q).round(1).to_string())

# ---------------------------------------------------------------
section("4. Amounts (amt)")
log(df["amt"].describe(
    percentiles=[0.001, 0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 0.999]).round(2).to_string())
log("\nNegative amounts:", int((df["amt"] < 0).sum()),
    "| zero amounts:", int((df["amt"] == 0).sum()))

positive = df["amt"] > 0
monthly_turnover = df[positive].groupby("client")["amt"].sum() / months_active
log("\nAverage monthly turnover per customer (positive amounts), quintile bounds:\n"
    + monthly_turnover.describe(percentiles=[0.2, 0.4, 0.6, 0.8]).round(0).to_string())

# ---------------------------------------------------------------
section("5. MCC, group, value")
log("Unique MCC codes:", df["mcc"].nunique())
top_mcc = df["mcc"].value_counts().head(25)
top = pd.DataFrame({"count": top_mcc, "share_%": (top_mcc / len(df) * 100).round(2)})
log("\nTop 25 MCC codes by number of transactions:\n" + top.to_string())


def share_table(col):
    """Transaction count and amount for each value of a column, absolute and in percent."""
    t = df.groupby(col, observed=True, dropna=False)["amt"].agg(count="size", amt_sum="sum")
    t["count_%"] = (t["count"] / t["count"].sum() * 100).round(2)
    t["amt_%"] = (t["amt_sum"] / t["amt_sum"].sum() * 100).round(2)
    t["amt_sum"] = (t["amt_sum"] / 1e6).round(1)
    return t.rename(columns={"amt_sum": "amt_mln"}).sort_values("count", ascending=False)


log("\ngroup:\n" + share_table("group").to_string())
log("\nvalue:\n" + share_table("value").to_string())
log("\ngroup x value, number of transactions:\n" + pd.crosstab(df["group"], df["value"]).to_string())

mcc_groups = df.groupby("mcc")["group"].nunique()
log("\nMCC codes assigned to more than one group:",
    int((mcc_groups > 1).sum()), "of", len(mcc_groups))

# ---------------------------------------------------------------
section("6. Lockdown period (2020-03-30 to 2020-05-10)")
lock = df["date"].between("2020-03-30", "2020-05-10")
log("Transactions in this period:", int(lock.sum()),
    "| customers:", df.loc[lock, "client"].nunique())

# ---------------------------------------------------------------
log(f"\nDone in {time.time() - t0:.0f} s.")
with open(REPORT, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Report saved to", os.path.abspath(REPORT))
