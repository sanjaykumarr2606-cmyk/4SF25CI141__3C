# Exploratory Data Analysis (EDA) and Feature Engineering - Google Play Store Apps

## Project Overview
This project performs comprehensive Exploratory Data Analysis (EDA) and Feature Engineering on the Google Play Store Apps dataset to uncover market trends, user engagement patterns, and monetization insights, while preparing a clean, feature-rich dataset for downstream machine learning tasks.

## Dataset Source
- **Source URL:** `https://raw.githubusercontent.com/krishnaik06/playstore-Dataset/main/googleplaystore.csv`
- **Original Local Copy:** `googleplaystore_original.csv`
- **Processed Output:** `googleplaystore_processed.csv`

## Objectives
1. Load and preserve the raw Google Play Store dataset.
2. Clean missing values, remove duplicate app entries, and standardize data types (Ratings, Reviews, Size, Installs, Price, Last Updated).
3. Conduct Exploratory Data Analysis (EDA) and generate 5 visualizations saved in `plots/`.
4. Engineer 12 meaningful features covering temporal, engagement, monetization, and categorical dimensions.
5. Export the final processed dataset (`googleplaystore_processed.csv`).

## Methodology
1. **Data Ingestion:** Load `googleplaystore.csv` directly from the GitHub raw URL and save `googleplaystore_original.csv`.
2. **Data Cleaning:**
   - Remove the corrupted row (`10472`) where values are shifted across columns.
   - Deduplicate apps by keeping the entry with the highest review count.
   - Clean `Reviews` (integer), `Size` (numeric MB), `Installs` (integer), `Price` (float USD), and `Last Updated` (datetime).
   - Impute missing `Rating` values using category medians and fill remaining categorical nulls.
3. **EDA & Visualization:** Generate 5 plots in `plots/`:
   - Rating distribution histogram
   - Top 10 app categories by count
   - Free vs. Paid app distribution & ratings
   - Log Installs vs. Log Reviews scatter plot
   - Feature correlation heatmap
4. **Feature Engineering:** Create 12 new features and save `googleplaystore_processed.csv`.

## 10 Key EDA Insights
1. **Free Apps Dominate:** Over 92% of apps on the Google Play Store are free to download.
2. **Top Categories:** `FAMILY`, `GAME`, and `TOOLS` account for the largest share of apps.
3. **High Average Ratings:** Most apps have ratings between 4.0 and 4.5, with a median around 4.3.
4. **Reviews vs. Installs:** There is a strong positive correlation between log-transformed reviews and log-transformed installs.
5. **Paid Apps Pricing:** Most paid apps are priced under $10, with a few high-priced outliers.
6. **App Size Distribution:** Most apps fall in the Medium (10-50 MB) or Small (<10 MB) size ranges, with `Varies with device` handled via median imputation.
7. **Content Rating:** The majority of apps are rated `Everyone`, followed by `Teen`.
8. **Update Recency:** Active apps updated more recently tend to maintain higher install counts and engagement.
9. **Paid vs. Free Ratings:** Paid apps show slightly higher median ratings than free apps.
10. **Category Competition:** Highly populated categories like `FAMILY` and `GAME` have intense competition but also the highest total install volumes.

## 12 Engineered Features
1. `Update_Year`: Year extracted from `Last Updated`.
2. `Update_Month`: Month extracted from `Last Updated`.
3. `Update_Weekday`: Day of the week extracted from `Last Updated`.
4. `Days_Since_Update`: Number of days elapsed since the app's last update relative to the latest date in the dataset.
5. `Log_Installs`: Natural log transformation (`log1p`) of `Installs`.
6. `Log_Reviews`: Natural log transformation (`log1p`) of `Reviews`.
7. `Review_To_Install_Ratio`: Ratio of `Reviews` to `Installs` measuring user engagement rate.
8. `Estimated_Revenue_USD`: Estimated gross revenue computed as `Price * Installs`.
9. `Is_Paid`: Binary indicator (`1` for Paid, `0` for Free).
10. `Primary_Genre`: Primary genre extracted from the `Genres` column.
11. `Size_Category`: Binned app size (`Small`, `Medium`, `Large`, `Extra Large`).
12. `Category_App_Count`: Total number of apps in the same `Category`.

## How to Run
```bash
pip install pandas numpy matplotlib seaborn
python eda_and_feature_engineering.py
```
