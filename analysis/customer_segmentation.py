"""
Customer Segmentation -- RFM Analysis
======================================
Segments customers by Recency, Frequency, and Monetary value, assigns
each customer to an actionable group (Champions, Loyal, At Risk, Lost,
etc.), and generates summary tables and visualizations.

Run directly to generate sample transaction data, compute RFM scores,
and save outputs to the output/ directory.
"""

from __future__ import annotations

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
OUTPUT_DIR = PROJECT_ROOT / "output"


# ---------------------------------------------------------------------------
# Sample data generation
# ---------------------------------------------------------------------------

def generate_sample_data(
    n_customers: int = 200,
    n_transactions: int = 2000,
    seed: int = 99,
) -> pd.DataFrame:
    """Generate realistic transaction data for RFM analysis.

    Parameters
    ----------
    n_customers : int
        Number of unique customers.
    n_transactions : int
        Total number of transactions to generate.
    seed : int
        Random seed.

    Returns
    -------
    pd.DataFrame
        Columns: customer_id, transaction_date, amount
    """
    rng = np.random.default_rng(seed)

    customer_ids = [f"CUST-{i:04d}" for i in range(1, n_customers + 1)]

    # Assign each customer a "behaviour profile" that controls how often
    # and how recently they buy, so the segments feel natural.
    profiles = rng.choice(
        ["champion", "loyal", "recent", "at_risk", "lost"],
        size=n_customers,
        p=[0.10, 0.20, 0.15, 0.25, 0.30],
    )

    date_ranges = {
        "champion": (0, 30),    # bought very recently
        "loyal": (0, 90),
        "recent": (0, 60),
        "at_risk": (90, 270),
        "lost": (270, 365),
    }
    freq_ranges = {
        "champion": (15, 40),
        "loyal": (8, 20),
        "recent": (2, 6),
        "at_risk": (5, 12),
        "lost": (1, 4),
    }
    amount_ranges = {
        "champion": (80, 500),
        "loyal": (40, 250),
        "recent": (20, 150),
        "at_risk": (30, 200),
        "lost": (10, 80),
    }

    reference_date = pd.Timestamp("2024-12-31")
    rows: list[dict] = []

    for cid, profile in zip(customer_ids, profiles):
        day_lo, day_hi = date_ranges[profile]
        freq_lo, freq_hi = freq_ranges[profile]
        amt_lo, amt_hi = amount_ranges[profile]

        n_txn = int(rng.integers(freq_lo, freq_hi + 1))
        for _ in range(n_txn):
            days_ago = int(rng.integers(day_lo, day_hi + 1))
            amount = round(float(rng.uniform(amt_lo, amt_hi)), 2)
            rows.append({
                "customer_id": cid,
                "transaction_date": reference_date - pd.Timedelta(days=days_ago),
                "amount": amount,
            })

    df = pd.DataFrame(rows)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# RFM computation
# ---------------------------------------------------------------------------

def compute_rfm(
    df: pd.DataFrame,
    reference_date: Optional[pd.Timestamp] = None,
    n_bins: int = 5,
) -> pd.DataFrame:
    """Calculate RFM scores for each customer.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain: customer_id, transaction_date, amount.
    reference_date : pd.Timestamp, optional
        Date from which recency is measured. Defaults to max date + 1 day.
    n_bins : int
        Number of quantile bins for scoring (default 5 = quintiles).

    Returns
    -------
    pd.DataFrame
        One row per customer with R, F, M values and scores.
    """
    df = df.copy()
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])

    if reference_date is None:
        reference_date = df["transaction_date"].max() + pd.Timedelta(days=1)

    rfm = (
        df.groupby("customer_id")
        .agg(
            recency=("transaction_date", lambda x: (reference_date - x.max()).days),
            frequency=("transaction_date", "count"),
            monetary=("amount", "sum"),
        )
        .round(2)
    )

    # Score: higher is better for F and M, lower is better for R.
    rfm["r_score"] = pd.qcut(rfm["recency"], q=n_bins, labels=False, duplicates="drop")
    rfm["r_score"] = rfm["r_score"].max() - rfm["r_score"]  # invert so lower recency = higher score

    rfm["f_score"] = pd.qcut(
        rfm["frequency"].rank(method="first"), q=n_bins, labels=False, duplicates="drop"
    )
    rfm["m_score"] = pd.qcut(
        rfm["monetary"].rank(method="first"), q=n_bins, labels=False, duplicates="drop"
    )

    # Composite RFM score (simple sum, 0-based)
    rfm["rfm_score"] = rfm["r_score"] + rfm["f_score"] + rfm["m_score"]

    return rfm


# ---------------------------------------------------------------------------
# Segmentation
# ---------------------------------------------------------------------------

SEGMENT_RULES: dict[str, tuple[int, int]] = {
    "Champions": (10, 12),
    "Loyal Customers": (7, 9),
    "Potential Loyalists": (5, 6),
    "At Risk": (3, 4),
    "Lost": (0, 2),
}


def assign_segments(rfm: pd.DataFrame) -> pd.DataFrame:
    """Assign each customer to a named segment based on composite RFM score.

    Parameters
    ----------
    rfm : pd.DataFrame
        Output of ``compute_rfm``.

    Returns
    -------
    pd.DataFrame
        Same DataFrame with an added ``segment`` column.
    """
    rfm = rfm.copy()

    def _label(score: int) -> str:
        for name, (lo, hi) in SEGMENT_RULES.items():
            if lo <= score <= hi:
                return name
        return "Unclassified"

    rfm["segment"] = rfm["rfm_score"].apply(_label)
    return rfm


def segment_summary(rfm: pd.DataFrame) -> pd.DataFrame:
    """Summary table with counts and averages per segment."""
    summary = (
        rfm.groupby("segment")
        .agg(
            customer_count=("recency", "size"),
            avg_recency_days=("recency", "mean"),
            avg_frequency=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            avg_rfm_score=("rfm_score", "mean"),
        )
        .round(2)
        .sort_values("avg_rfm_score", ascending=False)
    )
    summary["pct_of_total"] = (
        (summary["customer_count"] / summary["customer_count"].sum()) * 100
    ).round(1)
    return summary


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_segment_distribution(rfm: pd.DataFrame, output_dir: Path) -> Path:
    """Bar chart of customer counts per segment."""
    order = list(SEGMENT_RULES.keys())
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.countplot(data=rfm, y="segment", order=order, palette="viridis", ax=ax)
    ax.set_title("Customer Count by Segment")
    ax.set_xlabel("Number of Customers")
    ax.set_ylabel("")
    fig.tight_layout()
    path = output_dir / "segment_distribution.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_rfm_scatter(rfm: pd.DataFrame, output_dir: Path) -> Path:
    """Scatter plot: Recency vs. Monetary, colored by segment."""
    fig, ax = plt.subplots(figsize=(10, 6))
    palette = {
        "Champions": "#2563eb",
        "Loyal Customers": "#16a34a",
        "Potential Loyalists": "#eab308",
        "At Risk": "#f97316",
        "Lost": "#dc2626",
    }
    sns.scatterplot(
        data=rfm.reset_index(),
        x="recency",
        y="monetary",
        hue="segment",
        palette=palette,
        s=60,
        alpha=0.7,
        ax=ax,
    )
    ax.set_title("Customer Segments: Recency vs. Total Monetary Value")
    ax.set_xlabel("Recency (days since last purchase)")
    ax.set_ylabel("Total Monetary Value ($)")
    ax.legend(title="Segment", bbox_to_anchor=(1.02, 1), loc="upper left")
    fig.tight_layout()
    path = output_dir / "rfm_scatter.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_monetary_boxplot(rfm: pd.DataFrame, output_dir: Path) -> Path:
    """Box plot of monetary value distribution per segment."""
    order = list(SEGMENT_RULES.keys())
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.boxplot(data=rfm.reset_index(), x="segment", y="monetary", order=order, palette="coolwarm", ax=ax)
    ax.set_title("Monetary Value Distribution by Segment")
    ax.set_xlabel("")
    ax.set_ylabel("Total Spend ($)")
    plt.xticks(rotation=15)
    fig.tight_layout()
    path = output_dir / "monetary_boxplot.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the full RFM segmentation pipeline."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Generating sample transaction data ...")
    txn = generate_sample_data(n_customers=200, n_transactions=2000)
    print(f"Transactions: {len(txn)} rows, {txn['customer_id'].nunique()} customers\n")

    print("Computing RFM scores ...")
    rfm = compute_rfm(txn)

    print("Assigning segments ...")
    rfm = assign_segments(rfm)
    print()

    # --- Summary ---
    print("=" * 60)
    print("SEGMENT SUMMARY")
    print("=" * 60)
    summary = segment_summary(rfm)
    print(summary.to_string())
    print()

    # --- Export ---
    rfm_path = OUTPUT_DIR / "rfm_scores.csv"
    rfm.to_csv(rfm_path)
    print(f"Saved RFM scores -> {rfm_path}")

    summary_path = OUTPUT_DIR / "segment_summary.csv"
    summary.to_csv(summary_path)
    print(f"Saved segment summary -> {summary_path}")

    # --- Charts ---
    print("\nGenerating charts ...")
    p1 = plot_segment_distribution(rfm, OUTPUT_DIR)
    print(f"  -> {p1}")
    p2 = plot_rfm_scatter(rfm, OUTPUT_DIR)
    print(f"  -> {p2}")
    p3 = plot_monetary_boxplot(rfm, OUTPUT_DIR)
    print(f"  -> {p3}")

    print("\nDone.")


if __name__ == "__main__":
    main()
