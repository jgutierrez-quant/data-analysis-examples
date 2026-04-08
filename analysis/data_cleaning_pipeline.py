"""
Data Cleaning Pipeline
======================
A reusable, class-based cleaning pipeline with method chaining.  Handles
duplicates, missing values, outliers, type coercion, and string
normalization.  Generates a cleaning report showing exactly what changed.

Run directly to clean the included sample_sales.csv and print the report.
"""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Optional

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"


# ---------------------------------------------------------------------------
# Cleaning report
# ---------------------------------------------------------------------------

@dataclass
class CleaningStep:
    """Record of a single cleaning action."""
    action: str
    column: str | None
    rows_affected: int
    detail: str


@dataclass
class CleaningReport:
    """Accumulated log of all cleaning steps applied."""
    steps: list[CleaningStep] = field(default_factory=list)
    rows_before: int = 0
    rows_after: int = 0
    cols_before: int = 0
    cols_after: int = 0

    def add(
        self,
        action: str,
        column: str | None,
        rows_affected: int,
        detail: str = "",
    ) -> None:
        self.steps.append(CleaningStep(action, column, rows_affected, detail))

    def summary(self) -> str:
        """Human-readable summary of all cleaning actions."""
        lines = [
            "=" * 64,
            "DATA CLEANING REPORT",
            "=" * 64,
            f"Rows:    {self.rows_before} -> {self.rows_after}  "
            f"(delta {self.rows_after - self.rows_before:+d})",
            f"Columns: {self.cols_before} -> {self.cols_after}  "
            f"(delta {self.cols_after - self.cols_before:+d})",
            "-" * 64,
        ]
        for i, s in enumerate(self.steps, 1):
            col_str = f" [{s.column}]" if s.column else ""
            lines.append(f"  {i}. {s.action}{col_str}  -- {s.rows_affected} rows affected")
            if s.detail:
                lines.append(f"     {s.detail}")
        lines.append("=" * 64)
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# DataCleaner
# ---------------------------------------------------------------------------

MissingStrategy = Literal["drop", "mean", "median", "mode", "ffill", "value"]
OutlierMethod = Literal["iqr", "zscore"]


class DataCleaner:
    """Chainable data-cleaning pipeline.

    Usage
    -----
    >>> cleaned = (
    ...     DataCleaner(df)
    ...     .remove_duplicates()
    ...     .normalize_strings(["region", "customer_name"])
    ...     .fill_missing("unit_price", strategy="median")
    ...     .coerce_types({"quantity": "int", "unit_price": "float"})
    ...     .remove_outliers("unit_price", method="iqr")
    ...     .result()
    ... )
    """

    def __init__(self, df: pd.DataFrame) -> None:
        self._df = df.copy()
        self._report = CleaningReport(
            rows_before=len(df),
            cols_before=len(df.columns),
        )

    # ------------------------------------------------------------------
    # Duplicates
    # ------------------------------------------------------------------

    def remove_duplicates(
        self,
        subset: Optional[list[str]] = None,
        keep: Literal["first", "last", False] = "first",
    ) -> "DataCleaner":
        """Remove duplicate rows.

        Parameters
        ----------
        subset : list[str], optional
            Columns to consider. ``None`` means all columns.
        keep : str
            Which duplicate to keep.
        """
        n_before = len(self._df)
        self._df = self._df.drop_duplicates(subset=subset, keep=keep).reset_index(drop=True)
        n_removed = n_before - len(self._df)
        self._report.add("remove_duplicates", None, n_removed, f"keep={keep}")
        return self

    # ------------------------------------------------------------------
    # Missing values
    # ------------------------------------------------------------------

    def fill_missing(
        self,
        column: str,
        strategy: MissingStrategy = "median",
        fill_value: object = None,
        group_by: Optional[str] = None,
    ) -> "DataCleaner":
        """Fill missing values in *column* using the chosen strategy.

        Parameters
        ----------
        column : str
            Target column.
        strategy : MissingStrategy
            One of 'drop', 'mean', 'median', 'mode', 'ffill', 'value'.
        fill_value : object
            Used only when ``strategy='value'``.
        group_by : str, optional
            If provided, compute fill values within each group.
        """
        n_missing = int(self._df[column].isna().sum())
        if n_missing == 0:
            self._report.add("fill_missing", column, 0, "no missing values")
            return self

        if strategy == "drop":
            self._df = self._df.dropna(subset=[column]).reset_index(drop=True)
        elif strategy in ("mean", "median", "mode"):
            if group_by:
                grouped = self._df.groupby(group_by)[column]
                if strategy == "mean":
                    fill = grouped.transform("mean")
                elif strategy == "median":
                    fill = grouped.transform("median")
                else:
                    fill = grouped.transform(lambda x: x.mode().iloc[0] if not x.mode().empty else np.nan)
                self._df[column] = self._df[column].fillna(fill)
            else:
                if strategy == "mean":
                    self._df[column] = self._df[column].fillna(self._df[column].mean())
                elif strategy == "median":
                    self._df[column] = self._df[column].fillna(self._df[column].median())
                else:
                    mode_val = self._df[column].mode()
                    if not mode_val.empty:
                        self._df[column] = self._df[column].fillna(mode_val.iloc[0])
        elif strategy == "ffill":
            self._df[column] = self._df[column].ffill()
        elif strategy == "value":
            self._df[column] = self._df[column].fillna(fill_value)
        else:
            raise ValueError(f"Unknown strategy: {strategy!r}")

        remaining = int(self._df[column].isna().sum())
        filled = n_missing - remaining
        self._report.add("fill_missing", column, filled, f"strategy={strategy}")
        return self

    def drop_missing(self, columns: Optional[list[str]] = None) -> "DataCleaner":
        """Drop rows where any of *columns* is null.

        Parameters
        ----------
        columns : list[str], optional
            Columns to check. ``None`` checks all columns.
        """
        n_before = len(self._df)
        self._df = self._df.dropna(subset=columns).reset_index(drop=True)
        n_removed = n_before - len(self._df)
        cols_str = ", ".join(columns) if columns else "all"
        self._report.add("drop_missing", None, n_removed, f"columns: {cols_str}")
        return self

    # ------------------------------------------------------------------
    # Outliers
    # ------------------------------------------------------------------

    def remove_outliers(
        self,
        column: str,
        method: OutlierMethod = "iqr",
        threshold: float = 1.5,
    ) -> "DataCleaner":
        """Remove outlier rows based on a numeric column.

        Parameters
        ----------
        column : str
            Numeric column to evaluate.
        method : OutlierMethod
            'iqr' (uses ``threshold`` as IQR multiplier) or 'zscore'
            (uses ``threshold`` as z-score cutoff, commonly 3).
        threshold : float
            Sensitivity parameter.
        """
        n_before = len(self._df)
        col = self._df[column].dropna()

        if method == "iqr":
            q1 = col.quantile(0.25)
            q3 = col.quantile(0.75)
            iqr = q3 - q1
            lower = q1 - threshold * iqr
            upper = q3 + threshold * iqr
            mask = self._df[column].between(lower, upper) | self._df[column].isna()
            detail = f"IQR method, multiplier={threshold}, bounds=[{lower:.2f}, {upper:.2f}]"
        elif method == "zscore":
            mean = col.mean()
            std = col.std()
            if std == 0:
                self._report.add("remove_outliers", column, 0, "std=0, skipped")
                return self
            z = ((self._df[column] - mean) / std).abs()
            mask = (z <= threshold) | self._df[column].isna()
            detail = f"Z-score method, threshold={threshold}"
        else:
            raise ValueError(f"Unknown method: {method!r}")

        self._df = self._df.loc[mask].reset_index(drop=True)
        n_removed = n_before - len(self._df)
        self._report.add("remove_outliers", column, n_removed, detail)
        return self

    # ------------------------------------------------------------------
    # Type coercion
    # ------------------------------------------------------------------

    def coerce_types(self, type_map: dict[str, str]) -> "DataCleaner":
        """Cast columns to specified dtypes.

        Parameters
        ----------
        type_map : dict
            Mapping of column name to target type string (e.g. 'int',
            'float', 'str', 'datetime').
        """
        for col, dtype in type_map.items():
            try:
                if dtype == "datetime":
                    self._df[col] = pd.to_datetime(self._df[col], format="mixed", dayfirst=False)
                elif dtype in ("int", "int64"):
                    self._df[col] = pd.to_numeric(self._df[col], errors="coerce").astype("Int64")
                elif dtype in ("float", "float64"):
                    self._df[col] = pd.to_numeric(self._df[col], errors="coerce")
                else:
                    self._df[col] = self._df[col].astype(dtype)
                self._report.add("coerce_type", col, len(self._df), f"-> {dtype}")
            except Exception as exc:
                self._report.add("coerce_type", col, 0, f"FAILED: {exc}")
        return self

    # ------------------------------------------------------------------
    # String normalization
    # ------------------------------------------------------------------

    def normalize_strings(
        self,
        columns: list[str],
        case: Literal["lower", "upper", "title"] = "title",
        strip: bool = True,
    ) -> "DataCleaner":
        """Normalize string columns: strip whitespace and adjust case.

        Parameters
        ----------
        columns : list[str]
            String columns to normalize.
        case : str
            Target case: 'lower', 'upper', or 'title'.
        strip : bool
            Whether to strip leading/trailing whitespace.
        """
        for col in columns:
            if col not in self._df.columns:
                continue
            series = self._df[col].astype(str)
            if strip:
                series = series.str.strip()
            if case == "lower":
                series = series.str.lower()
            elif case == "upper":
                series = series.str.upper()
            elif case == "title":
                series = series.str.title()
            # Restore NaN where original was NaN
            series = series.where(self._df[col].notna(), other=np.nan)
            changed = int((self._df[col] != series).sum())
            self._df[col] = series
            self._report.add("normalize_strings", col, changed, f"case={case}, strip={strip}")
        return self

    def replace_empty_strings(
        self, columns: Optional[list[str]] = None
    ) -> "DataCleaner":
        """Replace empty strings and whitespace-only strings with NaN.

        Parameters
        ----------
        columns : list[str], optional
            Columns to check. ``None`` checks all object columns.
        """
        if columns is None:
            columns = self._df.select_dtypes(include="object").columns.tolist()
        total = 0
        for col in columns:
            mask = self._df[col].astype(str).str.strip().eq("")
            n = int(mask.sum())
            self._df.loc[mask, col] = np.nan
            total += n
        self._report.add("replace_empty_strings", None, total, f"columns: {', '.join(columns)}")
        return self

    # ------------------------------------------------------------------
    # Result
    # ------------------------------------------------------------------

    def result(self) -> pd.DataFrame:
        """Return the cleaned DataFrame."""
        self._report.rows_after = len(self._df)
        self._report.cols_after = len(self._df.columns)
        return self._df

    @property
    def report(self) -> CleaningReport:
        """Access the cleaning report (call after ``.result()``)."""
        self._report.rows_after = len(self._df)
        self._report.cols_after = len(self._df.columns)
        return self._report


# ---------------------------------------------------------------------------
# Before / after comparison
# ---------------------------------------------------------------------------

def compare_before_after(
    raw: pd.DataFrame,
    clean: pd.DataFrame,
    sample_cols: Optional[list[str]] = None,
) -> str:
    """Print a side-by-side comparison of raw vs. clean data.

    Parameters
    ----------
    raw : pd.DataFrame
    clean : pd.DataFrame
    sample_cols : list[str], optional
        Columns to include in the comparison snapshot.
    """
    buf = io.StringIO()
    buf.write("BEFORE / AFTER COMPARISON\n")
    buf.write("-" * 50 + "\n")
    buf.write(f"Rows:    {len(raw):>6}  ->  {len(clean):>6}\n")
    buf.write(f"Columns: {len(raw.columns):>6}  ->  {len(clean.columns):>6}\n\n")

    buf.write("Null counts (before):\n")
    nulls_before = raw.isnull().sum()
    for col in nulls_before[nulls_before > 0].index:
        buf.write(f"  {col}: {nulls_before[col]}\n")

    buf.write("\nNull counts (after):\n")
    nulls_after = clean.isnull().sum()
    if nulls_after.sum() == 0:
        buf.write("  (none)\n")
    else:
        for col in nulls_after[nulls_after > 0].index:
            buf.write(f"  {col}: {nulls_after[col]}\n")

    buf.write("\nDuplicate rows (before): "
              f"{raw.duplicated().sum()}\n")
    buf.write("Duplicate rows (after):  "
              f"{clean.duplicated().sum()}\n")

    if sample_cols:
        buf.write(f"\nSample (first 5 rows, columns: {sample_cols}):\n")
        buf.write("  BEFORE:\n")
        buf.write(raw[sample_cols].head().to_string(index=False))
        buf.write("\n  AFTER:\n")
        buf.write(clean[sample_cols].head().to_string(index=False))
        buf.write("\n")

    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    """Demonstrate the cleaning pipeline on sample_sales.csv."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = DATA_DIR / "sample_sales.csv"
    print(f"Loading {csv_path} ...")
    raw = pd.read_csv(csv_path)
    print(f"Raw data: {len(raw)} rows, {len(raw.columns)} columns\n")

    # --- Build the pipeline ---
    cleaner = DataCleaner(raw)
    cleaned = (
        cleaner
        .replace_empty_strings()
        .remove_duplicates()
        .normalize_strings(["region", "product_category", "product_name", "customer_name", "sales_rep"])
        .fill_missing("customer_name", strategy="value", fill_value="Unknown")
        .fill_missing("unit_price", strategy="median", group_by="product_category")
        .coerce_types({"date": "datetime", "quantity": "int", "unit_price": "float"})
        .remove_outliers("unit_price", method="iqr", threshold=1.5)
        .remove_outliers("quantity", method="zscore", threshold=3.0)
        .result()
    )

    # --- Report ---
    print(cleaner.report.summary())
    print()

    # --- Before / after ---
    comparison = compare_before_after(
        raw, cleaned,
        sample_cols=["date", "region", "product_name", "unit_price", "customer_name"],
    )
    print(comparison)

    # --- Save outputs ---
    clean_path = OUTPUT_DIR / "cleaned_sales.csv"
    cleaned.to_csv(clean_path, index=False)
    print(f"Saved cleaned data -> {clean_path}")

    report_path = OUTPUT_DIR / "cleaning_report.txt"
    report_path.write_text(cleaner.report.summary(), encoding="utf-8")
    print(f"Saved cleaning report -> {report_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
