import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Set style
sns.set_style("whitegrid")

# Create output directory if it doesn't exist
output_dir = "outputs/eda"
os.makedirs(output_dir, exist_ok=True)

def run_eda(file_path):
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    print("Data loaded. Shape:", df.shape)
    print(df.head())
    print(df.info())
    print(df.describe())

    # 1. Distribution of Price
    plt.figure(figsize=(10, 6))
    sns.histplot(df['price'], kde=True, bins=30)
    plt.title('Distribution of Car Prices')
    plt.xlabel('Price')
    plt.savefig(f"{output_dir}/price_distribution.png")
    plt.close()
    print("Saved price_distribution.png")

    # 2. Count of Cars by Model
    plt.figure(figsize=(12, 6))
    sns.countplot(y='model', data=df, order=df['model'].value_counts().index)
    plt.title('Count of Cars by Model')
    plt.savefig(f"{output_dir}/model_counts.png")
    plt.close()
    print("Saved model_counts.png")

    # 3. Price vs Year
    plt.figure(figsize=(10, 6))
    sns.boxplot(x='year', y='price', data=df)
    plt.title('Price vs Year')
    plt.xticks(rotation=45)
    plt.savefig(f"{output_dir}/price_vs_year.png")
    plt.close()
    print("Saved price_vs_year.png")
    
    # 4. Price vs Mileage
    plt.figure(figsize=(10, 6))
    sns.scatterplot(x='mileage', y='price', data=df, alpha=0.5)
    plt.title('Price vs Mileage')
    plt.savefig(f"{output_dir}/price_vs_mileage.png")
    plt.close()
    print("Saved price_vs_mileage.png")

    # 5. Correlation Heatmap (numerical only)
    plt.figure(figsize=(10, 8))
    numeric_df = df.select_dtypes(include=[np.number])
    sns.heatmap(numeric_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
    plt.title('Correlation Heatmap')
    plt.savefig(f"{output_dir}/correlation_heatmap.png")
    plt.close()
    print("Saved correlation_heatmap.png")

    print("EDA completed. Check outputs/eda folder.")

if __name__ == "__main__":
    # Assuming script is run from project root
    data_path = "data/bmw.csv"
    if os.path.exists(data_path):
        run_eda(data_path)
    else:
        # Fallback if running from src
        data_path = "../data/bmw.csv"
        if os.path.exists(data_path):
            run_eda(data_path)
        else:
            print("Error: data/bmw.csv not found.")
