# 🚗 BMW Used Car Price Prediction

## 📌 Project Overview

This project is an end-to-end Data Science and Machine Learning application designed to predict the market value of used BMW cars. It analyzes historical sales data to identify key price drivers and deploys a trained machine learning model via an interactive web application.

The project covers the entire ML lifecycle:

1.  **Exploratory Data Analysis (EDA)**: Understanding the data distribution and correlations.
2.  **Model Training**: Training multiple regression algorithms to find the best performer.
3.  **Deployment**: Serving the model through a user-friendly Streamlit interface.

## 📂 Dataset

The dataset (`data/bmw.csv`) contains information on used BMW cars, including:

- **model**: Car model (e.g., 3 Series, 5 Series, X5)
- **year**: Registration year
- **price**: Selling price (Target Variable)
- **transmission**: Type of gearbox (Automatic, Manual, Semi-Auto)
- **mileage**: Miles driven
- **fuelType**: Fuel source (Diesel, Petrol, Hybrid, etc.)
- **tax**: Road tax amount
- **mpg**: Miles per gallon
- **engineSize**: Engine capacity in liters

## 🚀 Features

- **Comprehensive EDA**: Automated generation of distribution plots, correlation heatmaps, and scatter plots saved to `outputs/eda/`.
- **Multi-Model Training**: Automatically trains and evaluates:
  - Linear Regression
  - Ridge / Lasso
  - Decision Trees
  - Random Forest
  - Gradient Boosting
  - XGBoost (if available)
- **Best Model Selection**: automatically selects the model with the highest $R^2$ score and saves it for inference.
- **Interactive Web App**: A beautiful Streamlit dashboard where users can input car details and get an instant price estimation.

## 🛠️ Tech Stack

- **Python 3.11**
- **Data Manipulation**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn
- **Machine Learning**: Scikit-Learn, XGBoost
- **Web Framework**: Streamlit

## ⚙️ Installation & Setup

### Prerequisites

- Anaconda or Miniconda (Recommended)
- Or Python installed globally

### Option 1: Using Conda (Recommended)

1.  **Create the environment**:
    ```bash
    conda env create -f environment.yml
    ```
2.  **Activate the environment**:
    ```bash
    conda activate bmw_price_prediction
    ```

### Option 2: Using Pip

1.  **Install dependencies**:
    ```bash
    pip install -r requirements.txt
    ```

## 🏃‍♂️ How to Run

### 1. Run the Full Pipeline

We provide a helper script to run the EDA, Training, and App launch in one go (Windows PowerShell):

```powershell
./run_project.ps1
```

### 2. Manual Execution

If you prefer to run steps individually:

**Step A: Exploratory Data Analysis**
Generates plots in `outputs/eda/` to help you understand the data.

```bash
python src/eda.py
```

**Step B: Train Models**
Trains models, saves metrics to `outputs/model_results.csv`, and saves the best model to `models/best_model.pkl`.

```bash
python src/train.py
```

**Step C: Launch the App**
Starts the web server for predictions.

```bash
streamlit run app.py
```

## 📁 Project Structure

```
├── data/
│   └── bmw.csv              # Raw dataset
├── models/
│   └── best_model.pkl       # Serialized best performing model
├── outputs/
│   ├── eda/                 # Generated plots (price_dist, correlations, etc.)
│   └── model_results.csv    # Performance metrics of all trained models
├── src/
│   ├── eda.py               # Script for data analysis
│   └── train.py             # Script for model training and evaluation
├── app.py                   # Streamlit application entry point
├── environment.yml          # Consa environment definition
├── requirements.txt         # Pip requirements
├── run_project.ps1          # Automation script
└── README.md                # Project documentation
```

## 📊 Model Performance

After running `src/train.py`, check `outputs/model_results.csv` to see the breakdown of MAE, MSE, and R2 scores for each algorithm. The app automatically loads the model with the best performance.

---

**Author**: Built with Google Antigravity

# Subscribe & like

If you found this project helpful, please consider subscribing to my channel and liking the repository!

### watch the more videos on data science & AI

[CODE WITH BHUTTA G](https://www.youtube.com/@CODEWITHBHUTTAG)

[AI & Data Science videos](https://youtube.com/playlist?list=PLYuotaueOE17B2JdVLWBn_GcAgBJcrY-i&si=hdDPkY0V4C1095FT)
