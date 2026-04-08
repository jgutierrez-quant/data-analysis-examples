"""
Sales Analysis
==============
End-to-end analysis of a sales dataset: cleaning, aggregation, trend
calculation, and visualization.

Run directly to generate sample data, perform the analysis, and save
charts + summary CSV to the output/ directory.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"


# ---------------------------------------------------------------------------
# Sample data generation
# ---------------------------------------------------------------------------

def generate_sample_data(
    n_rows: int = 500,
    seed: int = 42,
    save_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Create a realistic sales dataset with intentional messiness.

    Parameters
    ----------
    n_rows : int
        Number of rows to generate.
    seed : int
        Random seed for reproducibility.
    save_path : Path, optional
        If provided, write the DataFrame to CSV at this location.

    Returns
    -------
    pd.DataFrame
    """
    rng = np.random.default_rng(seed)

    regions = ["West", "East", "North", "South"]
    categories = ["Electronics", "Office Supplies", "Furniture"]
    products = {
        "Electronics": [
            ("Wireless Mouse", 29.99),
            ("Monitor 27in", 319.99),
            ("USB Hub", 19.99),
            ("Keyboard", 49.99),
            ("Webcam HD", 59.99),
            ("Bluetooth Speaker", 39.99),
            ("Laptop Stand", 44.99),
            ("Portable SSD", 89.99),
        ],
        "Office Supplies": [
            ("Printer Paper", 8.49),
            ("Sticky Notes", 3.99),
            ("Highlighters", 1.99),
            ("Notebooks", 4.99),
            ("Binder Clips", 2.49),
            ("Envelopes", 0.15),
            ("Planner", 14.99),
            ("Tape Dispenser", 6.49),
        ],
        "Furniture": [
            ("Standing Desk", 449.00),
            ("Ergonomic Chair", 289.00),
            ("Bookshelf", 179.99),
            ("Filing Cabinet", 199.00),
            ("Monitor Stand", 89.99),
            ("Desk Lamp", 34.99),
            ("Office Chair", 349.00),
            ("Side Table", 149.99),
        ],
    }
    customers = [
        "Acme Corp", "Bolt Industries", "Summit LLC", "Peak Ventures",
        "River Tech", "Cascade Inc", "Horizon Group", "Apex Solutions",
    ]
    reps = ["Maria Lopez", "James Chen", "David Kim", "Sarah Patel"]

    dates = pd.date_range("2024-01-01", "2024-12-31", freq="D")

    rows: list[dict] = []
    for i in range(n_rows):
        cat = rng.choice(categories)
        product_name, base_price = products[cat][rng.integers(0, len(products[cat]))]
        region = rng.choice(regions)
        # Introduce mixed case randomly
        if rng.random() < 0.08:
            region = region.upper() if rng.random() < 0.5 else region.lower()

        date = rng.choice(dates)
        # Introduce inconsistent date format ~5% of the time
        date_str = (
            date.strftime("%m/%d/%Y") if rng.random() < 0.05
            else date.strftime("%Y-%m-%d")
        )

        qty = int(rng.integers(1, 20))
        price = round(base_price * rng.uniform(0.9, 1.1), 2)

        customer = rng.choice(customers) if rng.random() > 0.04 else ""

        rows.append({
            "order_id": 1001 + i,
            "date": date_str,
            "region": region,
            "product_category": cat,
            "product_name": product_name,
            "quantity": qty,
            "unit_price": price,
            "customer_name": customer,
            "sales_rep": rng.choice(reps),
        })

    # Inject ~2% duplicate rows
    n_dupes = max(1, n_rows // 50)
    dupe_indices = rng.integers(0, len(rows), size=n_dupes)
    for idx in dupe_indices:
        rows.append(rows[idx].copy())

    df = pd.DataFrame(rows)

    # Inject some NaN unit_price values (~3%)
    null_mask = rng.random(len(df)) < 0.03
    df.loc[null_mask, "unit_price"] = np.nan

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(save_path, index=False)

    return df


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------

def clean_sales_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw sales data and return a tidy DataFrame.

    Steps
    -----
    1. Drop exact duplicate rows.
    2. Normalize region to title case.
    3. Parse dates with mixed formats.
    4. Forward-fill / median-fill missing prices.
    5. Drop rows still missing critical fields.
    6. Compute revenue column.
    """
    df = df.copy()

    # 1. Duplicates
    n_before = len(df)
    df = df.drop_duplicates()
    n_dupes = n_before - len(df)
    print(f"  Removed {n_dupes} duplicate rows.")

    # 2. Region normalization
    df["region"] = df["region"].str.strip().str.title()

    # 3. Dates
    df["date"] = pd.to_datetime(df["date"], format="mixed", dayfirst=False)

    # 4. Missing prices -- fill with category median
    if df["unit_price"].isna().any():
        n_missing = df["unit_price"].isna().sum()
        medians = df.groupby("product_category")["unit_price"].transform("median")
        df["unit_price"] = df["unit_price"].fillna(medians)
        print(f"  Filled {n_missing} missing unit_price values with category median.")

    # 5. Missing customer names -- fill with 'Unknown'
    df["customer_name"] = df["customer_name"].replace("", np.nan).fillna("Unknown")

    # 6. Revenue
    df["revenue"] = (df["quantity"] * df["unit_price"]).round(2)

    # 7. Sort
    df = df.sort_values("date").reset_index(drop=True)

    return df


# ---------------------------------------------------------------------------
# Analysis functions
# ---------------------------------------------------------------------------

def revenue_by_region(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate revenue and order count by region."""
    agg = (
        df.groupby("region")
        .agg(
            total_revenue=("revenue", "sum"),
            order_count=("order_id", "nunique"),
            avg_order_value=("revenue", "mean"),
        )
        .round(2)
        .sort_values("total_revenue", ascending=False)
    )
    return agg


def revenue_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate revenue by product category."""
    agg = (
        df.groupby("product_category")
        .agg(
            total_revenue=("revenue", "sum"),
            units_sold=("quantity", "sum"),
            avg_unit_price=("unit_price", "mean"),
        )
        .round(2)
        .sort_values("total_revenue", ascending=False)
    )
    return agg


def monthly_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Monthly revenue totals with month-over-month growth rate."""
    df = df.copy()
    df["month"] = df["date"].dt.to_period("M")
    monthly = (
        df.groupby("month")
        .agg(total_revenue=("revenue", "sum"), order_count=("order_id", "nunique"))
        .round(2)
    )
    monthly["mom_growth_pct"] = monthly["total_revenue"].pct_change().mul(100).round(2)
    return monthly


def top_bottom_performers(
    df: pd.DataFrame, n: int = 5
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return top-N and bottom-N products by total revenue."""
    product_rev = (
        df.groupby("product_name")["revenue"]
        .sum()
        .round(2)
        .sort_values(ascending=False)
    )
    return product_rev.head(n).to_frame(), product_rev.tail(n).to_frame()


def summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Extended summary statistics for numeric columns."""
    desc = df[["quantity", "unit_price", "revenue"]].describe().T
    desc["median"] = df[["quantity", "unit_price", "revenue"]].median()
    desc["skew"] = df[["quantity", "unit_price", "revenue"]].skew().round(4)
    desc["iqr"] = desc["75%"] - desc["25%"]
    return desc.round(2)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_monthly_trend(monthly: pd.DataFrame, output_dir: Path) -> Path:
    """Line chart of monthly revenue with growth annotation."""
    fig, ax1 = plt.subplots(figsize=(12, 5))

    months = [str(p) for p in monthly.index]
    ax1.plot(months, monthly["total_revenue"], marker="o", linewidth=2, color="#2563eb")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Revenue ($)", color="#2563eb")
    ax1.tick_params(axis="y", labelcolor="#2563eb")
    ax1.set_title("Monthly Revenue Trend")

    ax2 = ax1.twinx()
    growth = monthly["mom_growth_pct"].fillna(0)
    colors = ["#16a34a" if g >= 0 else "#dc2626" for g in growth]
    ax2.bar(months, growth, alpha=0.3, color=colors, width=0.4)
    ax2.set_ylabel("MoM Growth %", color="#6b7280")
    ax2.tick_params(axis="y", labelcolor="#6b7280")

    plt.xticks(rotation=45, ha="right")
    fig.tight_layout()
    path = output_dir / "monthly_revenue_trend.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_category_bar(cat_df: pd.DataFrame, output_dir: Path) -> Path:
    """Horizontal bar chart of revenue by product category."""
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(
        x="total_revenue",
        y=cat_df.index,
        data=cat_df.reset_index(),
        palette="Blues_d",
        ax=ax,
    )
    ax.set_xlabel("Total Revenue ($)")
    ax.set_ylabel("")
    ax.set_title("Revenue by Product Category")
    for i, v in enumerate(cat_df["total_revenue"]):
        ax.text(v + 50, i, f"${v:,.0f}", va="center", fontsize=9)
    fig.tight_layout()
    path = output_dir / "category_revenue_bar.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_region_month_heatmap(df: pd.DataFrame, output_dir: Path) -> Path:
    """Heatmap of revenue by region and month."""
    df = df.copy()
    df["month"] = df["date"].dt.strftime("%Y-%m")
    pivot = df.pivot_table(
        values="revenue", index="region", columns="month", aggfunc="sum", fill_value=0
    ).round(0)

    fig, ax = plt.subplots(figsize=(14, 4))
    sns.heatmap(pivot, annot=True, fmt=",.0f", cmap="YlOrRd", linewidths=0.5, ax=ax)
    ax.set_title("Revenue Heatmap: Region x Month")
    ax.set_ylabel("")
    ax.set_xlabel("")
    fig.tight_layout()
    path = output_dir / "region_month_heatmap.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full sales analysis pipeline."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load or generate data ---
    csv_path = DATA_DIR / "sample_sales.csv"
    if csv_path.exists():
        print(f"Loading data from {csv_path}")
        raw = pd.read_csv(csv_path)
    else:
        print("Generating sample sales data ...")
        raw = generate_sample_data(n_rows=500, save_path=csv_path)

    print(f"Raw data: {len(raw)} rows, {len(raw.columns)} columns\n")

    # --- Clean ---
    print("Cleaning data ...")
    df = clean_sales_data(raw)
    print(f"Clean data: {len(df)} rows\n")

    # --- Analysis ---
    print("=" * 60)
    print("REVENUE BY REGION")
    print("=" * 60)
    region_df = revenue_by_region(df)
    print(region_df.to_string())
    print()

    print("=" * 60)
    print("REVENUE BY PRODUCT CATEGORY")
    print("=" * 60)
    cat_df = revenue_by_category(df)
    print(cat_df.to_string())
    print()

    print("=" * 60)
    print("MONTHLY REVENUE & GROWTH")
    print("=" * 60)
    monthly = monthly_revenue(df)
    print(monthly.to_string())
    print()

    print("=" * 60)
    print("TOP 5 PRODUCTS BY REVENUE")
    print("=" * 60)
    top, bottom = top_bottom_performers(df)
    print(top.to_string())
    print()

    print("=" * 60)
    print("BOTTOM 5 PRODUCTS BY REVENUE")
    print("=" * 60)
    print(bottom.to_string())
    print()

    print("=" * 60)
    print("SUMMARY STATISTICS")
    print("=" * 60)
    stats = summary_statistics(df)
    print(stats.to_string())
    print()

    # --- Export summary ---
    summary_path = OUTPUT_DIR / "sales_summary.csv"
    region_df.to_csv(summary_path)
    print(f"Saved summary CSV -> {summary_path}")

    # --- Charts ---
    print("\nGenerating charts ...")
    p1 = plot_monthly_trend(monthly, OUTPUT_DIR)
    print(f"  -> {p1}")
    p2 = plot_category_bar(cat_df, OUTPUT_DIR)
    print(f"  -> {p2}")
    p3 = plot_region_month_heatmap(df, OUTPUT_DIR)
    print(f"  -> {p3}")

    print("\nDone.")


if __name__ == "__main__":
    main()
