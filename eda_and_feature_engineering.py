import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

DATA_URL = "https://raw.githubusercontent.com/krishnaik06/playstore-Dataset/main/googleplaystore.csv"


def load_and_save_original(url: str, output_path: str = "googleplaystore_original.csv") -> pd.DataFrame:
    df = pd.read_csv(url)
    df.to_csv(output_path, index=False)
    print(f"Loaded dataset with shape {df.shape} and saved original copy to {output_path}")
    return df


def parse_size_to_mb(size_val: str) -> float:
    if pd.isna(size_val):
        return np.nan
    s = str(size_val).strip()
    if s == "Varies with device":
        return np.nan
    if s.endswith("M"):
        return float(s[:-1])
    if s.endswith("k"):
        return float(s[:-1]) / 1024.0
    try:
        return float(s)
    except ValueError:
        return np.nan


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    # Remove known corrupted row where Rating > 5
    df = df[df["Rating"] <= 5].copy() if "Rating" in df.columns else df
    df = df[df["Category"] != "1.9"].copy()

    # Convert Reviews to numeric before deduplication
    df["Reviews"] = pd.to_numeric(df["Reviews"], errors="coerce")

    # Deduplicate by App keeping the entry with maximum Reviews
    df = df.sort_values("Reviews", ascending=False).drop_duplicates(subset=["App"], keep="first")

    # Clean Installs
    df["Installs"] = (
        df["Installs"]
        .astype(str)
        .str.replace("+", "", regex=False)
        .str.replace(",", "", regex=False)
    )
    df["Installs"] = pd.to_numeric(df["Installs"], errors="coerce").fillna(0).astype(int)

    # Clean Price
    df["Price"] = df["Price"].astype(str).str.replace("$", "", regex=False)
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce").fillna(0.0)

    # Clean Size to MB
    df["Size_MB"] = df["Size"].apply(parse_size_to_mb)
    df["Size_MB"] = df["Size_MB"].fillna(df["Size_MB"].median())

    # Clean Last Updated to datetime
    df["Last Updated"] = pd.to_datetime(df["Last Updated"], errors="coerce")

    # Impute missing Rating using Category median, then overall median
    df["Rating"] = df.groupby("Category")["Rating"].transform(
        lambda x: x.fillna(x.median())
    )
    df["Rating"] = df["Rating"].fillna(df["Rating"].median())

    # Fill remaining categorical nulls
    for col in ["Type", "Content Rating", "Current Ver", "Android Ver"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].mode()[0])

    df["Reviews"] = df["Reviews"].fillna(0).astype(int)
    df = df.dropna(subset=["Last Updated"]).reset_index(drop=True)
    print(f"Cleaned dataset shape: {df.shape}")
    return df


def generate_eda_plots(df: pd.DataFrame, plots_dir: str = "plots") -> None:
    os.makedirs(plots_dir, exist_ok=True)
    sns.set_theme(style="whitegrid")

    # 1. Rating Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df["Rating"], bins=25, kde=True, color="steelblue")
    plt.title("Distribution of App Ratings")
    plt.xlabel("Rating")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "1_rating_distribution.png"))
    plt.close()

    # 2. Top 10 Categories by App Count
    plt.figure(figsize=(10, 6))
    top_cats = df["Category"].value_counts().head(10)
    sns.barplot(x=top_cats.values, y=top_cats.index, palette="viridis")
    plt.title("Top 10 App Categories by Count")
    plt.xlabel("Number of Apps")
    plt.ylabel("Category")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "2_top_10_categories.png"))
    plt.close()

    # 3. Free vs Paid Ratings Boxplot
    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x="Type", y="Rating", palette="Set2")
    plt.title("App Ratings: Free vs Paid")
    plt.xlabel("App Type")
    plt.ylabel("Rating")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "3_free_vs_paid_ratings.png"))
    plt.close()

    # 4. Log Installs vs Log Reviews
    plt.figure(figsize=(8, 5))
    sns.scatterplot(x=np.log1p(df["Installs"]), y=np.log1p(df["Reviews"]), alpha=0.4, color="teal")
    plt.title("Log Installs vs Log Reviews")
    plt.xlabel("Log(Installs + 1)")
    plt.ylabel("Log(Reviews + 1)")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "4_log_installs_vs_reviews.png"))
    plt.close()

    # 5. Correlation Heatmap
    plt.figure(figsize=(8, 6))
    num_cols = ["Rating", "Reviews", "Size_MB", "Installs", "Price"]
    corr = df[num_cols].corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(plots_dir, "5_correlation_heatmap.png"))
    plt.close()

    print(f"Saved 5 EDA plots to '{plots_dir}/'")


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    max_date = df["Last Updated"].max()

    # Temporal features
    df["Update_Year"] = df["Last Updated"].dt.year
    df["Update_Month"] = df["Last Updated"].dt.month
    df["Update_Weekday"] = df["Last Updated"].dt.day_name()
    df["Days_Since_Update"] = (max_date - df["Last Updated"]).dt.days

    # Engagement & Log features
    df["Log_Installs"] = np.log1p(df["Installs"])
    df["Log_Reviews"] = np.log1p(df["Reviews"])
    df["Review_To_Install_Ratio"] = np.where(
        df["Installs"] > 0, df["Reviews"] / df["Installs"], 0.0
    )

    # Monetization features
    df["Estimated_Revenue_USD"] = df["Price"] * df["Installs"]
    df["Is_Paid"] = (df["Type"] == "Paid").astype(int)

    # Categorical & Size features
    df["Primary_Genre"] = df["Genres"].astype(str).apply(lambda x: x.split(";")[0].strip())
    df["Size_Category"] = pd.cut(
        df["Size_MB"],
        bins=[-np.inf, 10, 50, 100, np.inf],
        labels=["Small", "Medium", "Large", "Extra Large"],
    )
    df["Category_App_Count"] = df.groupby("Category")["App"].transform("count")

    print("Engineered 12 new features successfully.")
    return df


def main() -> None:
    raw_df = load_and_save_original(DATA_URL, "googleplaystore_original.csv")
    clean_df = clean_dataset(raw_df)
    generate_eda_plots(clean_df, "plots")
    processed_df = engineer_features(clean_df)
    processed_df.to_csv("googleplaystore_processed.csv", index=False)
    print(f"Saved processed dataset with shape {processed_df.shape} to 'googleplaystore_processed.csv'")


if __name__ == "__main__":
    main()
