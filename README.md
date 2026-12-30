# Malaysia COVID-19 Clusters: Data Quality and Dashboard

AAK6163 group project by Homam Fadel, Youssef Alrajab and Saleban Farah Mohamed.

**Question:** which states and cluster settings should outbreak-response teams prioritise, based on deaths per 1,000 cases and median cluster size?

**Data:** MOH Malaysia `clusters.csv`, 7,364 clusters, March 2020 to April 2025. Source: https://github.com/MoH-Malaysia/covid19-public

## How to run
1. `pip install -r requirements.txt`
2. Open the `Notebooks` folder and run the notebooks in order.

## Notebooks
- `01_data_description`: dataset and data dictionary
- `02_profiling_eda`: summary statistics and plots
- `03_quality_checks`: quality checks, missing values and outliers
- `04_treatment`: how each problem is treated