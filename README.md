# Data Analysis Examples

**Python data analysis, cleaning, and visualization using pandas, matplotlib, and seaborn.**

A collection of production-quality data analysis scripts demonstrating end-to-end workflows commonly requested in freelance data analysis engagements.

---

## What's Demonstrated

### Sales Analysis (`analysis/sales_analysis.py`)
- Loading and cleaning CSV data with type corrections
- Revenue breakdowns by region, product category, and month
- Month-over-month growth rate calculations
- Top and bottom performer identification
- Summary statistics with custom metrics beyond `describe()`
- Automated chart generation (line charts, bar charts, heatmaps)
- Clean summary export to CSV

### Customer Segmentation (`analysis/customer_segmentation.py`)
- RFM (Recency, Frequency, Monetary) analysis from transaction data
- Score-based customer segmentation into actionable groups
- Segment profiling with counts, averages, and distributions
- Visualization of customer segments and value distribution

### Data Cleaning Pipeline (`analysis/data_cleaning_pipeline.py`)
- Reusable `DataCleaner` class with method chaining
- Duplicate detection and removal
- Missing value handling with configurable strategies (mean, median, mode, forward fill, drop)
- Outlier detection using IQR and z-score methods
- Type coercion and string normalization
- Automated cleaning report generation with before/after comparison

---

## Quick Start

```bash
pip install -r requirements.txt
```

Each script includes a `generate_sample_data()` function and an `if __name__ == "__main__"` block, so you can run any of them immediately:

```bash
python analysis/sales_analysis.py
python analysis/customer_segmentation.py
python analysis/data_cleaning_pipeline.py
```

Output files (charts, cleaned CSVs, reports) are saved to the `output/` directory.

---

## Requirements

- Python 3.10+
- pandas
- matplotlib
- seaborn
- numpy

---

## Project Structure

```
data-analysis-examples/
├── analysis/
│   ├── sales_analysis.py
│   ├── customer_segmentation.py
│   └── data_cleaning_pipeline.py
├── data/
│   └── sample_sales.csv
├── output/
├── requirements.txt
└── README.md
```

---

## License

MIT
