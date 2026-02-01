import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
try:
    from xgboost import XGBRegressor
except ImportError:
    XGBRegressor = None

def load_data(file_path):
    print(f"Loading data from {file_path}...")
    df = pd.read_csv(file_path)
    
    # Strip whitespace from string columns
    df_obj = df.select_dtypes(['object'])
    df[df_obj.columns] = df_obj.apply(lambda x: x.str.strip())
    
    return df

def train_and_evaluate(data_path, model_save_path):
    df = load_data(data_path)
    
    # Separate features and target
    X = df.drop('price', axis=1)
    y = df['price']
    
    # Identify categorical and numerical columns
    categorical_features = ['model', 'transmission', 'fuelType']
    numerical_features = ['year', 'mileage', 'tax', 'mpg', 'engineSize']
    
    # Preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', StandardScaler(), numerical_features),
            ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
        ])
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Define models
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(),
        "Lasso": Lasso(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=100, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(random_state=42)
    }
    
    if XGBRegressor:
        models["XGBoost"] = XGBRegressor(n_estimators=100, random_state=42)
    
    results = []
    best_model = None
    best_score = -np.inf
    best_model_name = ""
    
    print("\nTraining models...")
    for name, model in models.items():
        # Create pipeline: Preprocessor + Model
        clf = Pipeline(steps=[('preprocessor', preprocessor),
                              ('regressor', model)])
        
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        
        r2 = r2_score(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        
        print(f"Model: {name}")
        print(f"  R2: {r2:.4f}")
        print(f"  MAE: {mae:.2f}")
        print(f"  MSE: {mse:.2f}")
        print(f"  RMSE: {rmse:.2f}")
        print("-" * 30)
        
        results.append({
            "Model": name,
            "R2": r2,
            "MAE": mae,
            "MSE": mse,
            "RMSE": rmse
        })
        
        if r2 > best_score:
            best_score = r2
            best_model = clf
            best_model_name = name
            
    print(f"\nBest Model: {best_model_name} with R2: {best_score:.4f}")
    
    # Save the best model
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    joblib.dump(best_model, model_save_path)
    print(f"Model saved to {model_save_path}")
    
    # Save results to csv
    results_df = pd.DataFrame(results)
    results_df.to_csv("outputs/model_results.csv", index=False)
    print("Results saved to outputs/model_results.csv")

if __name__ == "__main__":
    data_path = "data/bmw.csv"
    if not os.path.exists(data_path):
        data_path = "../data/bmw.csv" # Fallback
    
    train_and_evaluate(data_path, "models/best_model.pkl")
