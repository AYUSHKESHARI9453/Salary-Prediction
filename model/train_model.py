"""
Salary Prediction - Model Training Module

This script loads/generates data, preprocesses it, trains a Linear Regression model,
evaluates performance, and saves the trained model for use in the Streamlit app.
"""

import os
import pickle
import sys
from pathlib import Path

# Use project-local config for matplotlib (avoids permission issues)
PROJECT_ROOT_FOR_MPL = Path(__file__).resolve().parent.parent
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT_FOR_MPL / ".mplconfig"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Add parent directory to path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

DATA_PATH = PROJECT_ROOT / "data" / "salary_data.csv"
MODEL_PATH = PROJECT_ROOT / "model" / "salary_model.pkl"
PLOTS_DIR = PROJECT_ROOT / "model" / "plots"


def ensure_dataset_exists() -> Path:
    """
    Ensure salary_data.csv exists. If not, generate synthetic dataset.
    Returns path to the dataset.
    """
    if not DATA_PATH.exists():
        print("Dataset not found. Generating synthetic dataset...")
        from data.generate_data import generate_synthetic_salary_data

        DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
        df = generate_synthetic_salary_data(500)
        df.to_csv(DATA_PATH, index=False)
        print(f"Generated dataset saved to {DATA_PATH}")
    return DATA_PATH


def load_and_preprocess(data_path: Path) -> tuple[pd.DataFrame, pd.Series, dict]:
    """
    Load dataset, handle missing values, encode categorical variables.
    Returns (X, y, encoders_dict) for use in training and prediction.
    """
    df = pd.read_csv(data_path)

    # Handle missing values - drop rows with any NaN (or fill with median/mode)
    if df.isnull().any().any():
        print("Handling missing values...")
        # Fill numeric with median, categorical with mode
        for col in df.select_dtypes(include=[np.number]).columns:
            df[col].fillna(df[col].median(), inplace=True)
        for col in df.select_dtypes(include=["object"]).columns:
            df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown", inplace=True)

    # Separate features and target
    # Use years_experience, education_level, age for prediction (job_title is optional)
    feature_cols = ["years_experience", "education_level", "age"]
    X = df[feature_cols].copy()
    y = df["salary"]

    # Encode education_level (categorical)
    le_education = LabelEncoder()
    X["education_level_encoded"] = le_education.fit_transform(X["education_level"])
    X = X[["years_experience", "education_level_encoded", "age"]]

    encoders = {"education": le_education}

    return X, y, encoders


def train_and_evaluate(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[LinearRegression, dict]:
    """
    Train Linear Regression model and evaluate with R², MAE, MSE.
    Returns (trained_model, metrics_dict).
    """
    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "r2_score": r2_score(y_test, y_pred),
        "mae": mean_absolute_error(y_test, y_pred),
        "mse": mean_squared_error(y_test, y_pred),
    }
    return model, metrics


def create_visualizations(df: pd.DataFrame, y_pred: np.ndarray, y_test: np.ndarray) -> None:
    """
    Create regression line plot and correlation heatmap.
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Regression line: Years of Experience vs Salary
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(df["years_experience"], y_test, alpha=0.5, label="Actual", color="steelblue")
    ax.scatter(df["years_experience"], y_pred, alpha=0.5, label="Predicted", color="coral", marker="x")
    # Plot regression line (we need to fit a simple line for exp vs salary for visualization)
    z = np.polyfit(df["years_experience"], y_pred, 1)
    p = np.poly1d(z)
    x_line = np.linspace(df["years_experience"].min(), df["years_experience"].max(), 100)
    ax.plot(x_line, p(x_line), "r--", linewidth=2, label="Regression Line")
    ax.set_xlabel("Years of Experience")
    ax.set_ylabel("Salary ($)")
    ax.set_title("Salary vs Years of Experience (Regression Line)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "regression_line.png", dpi=150)
    plt.close()

    # Correlation heatmap
    numeric_df = df[["years_experience", "age"]].copy()
    numeric_df["salary"] = y_test
    if "education_level_encoded" in df.columns:
        numeric_df["education_level"] = df["education_level_encoded"]
    corr = numeric_df.corr()

    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax)
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    print(f"Visualizations saved to {PLOTS_DIR}")


def predict_salary(
    years_experience: float,
    education_level: str,
    age: int,
    model: LinearRegression,
    encoders: dict,
) -> float:
    """
    Predict salary given years of experience, education level, and age.

    Args:
        years_experience: Number of years of work experience
        education_level: One of "High School", "Bachelor's", "Master's", "PhD"
        age: Age in years
        model: Trained LinearRegression model
        encoders: Dict with 'education' LabelEncoder

    Returns:
        Predicted salary value
    """
    le = encoders["education"]
    try:
        education_encoded = le.transform([education_level])[0]
    except ValueError:
        # If unknown education level, use Bachelor's (index 1 typically)
        education_levels = list(le.classes_)
        education_encoded = le.transform(["Bachelor's"])[0] if "Bachelor's" in education_levels else 0

    X = np.array([[years_experience, education_encoded, age]])
    return float(model.predict(X)[0])


def main() -> None:
    """Main training pipeline."""
    print("=" * 50)
    print("Salary Prediction - Model Training")
    print("=" * 50)

    # 1. Ensure dataset exists
    data_path = ensure_dataset_exists()

    # 2. Load and preprocess
    X, y, encoders = load_and_preprocess(data_path)
    print(f"\nDataset shape: {X.shape[0]} samples, {X.shape[1]} features")

    # 3. Split 80/20
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # 4. Train and evaluate
    model, metrics = train_and_evaluate(X_train, X_test, y_train, y_test)
    print("\n--- Model Evaluation ---")
    print(f"R² Score:  {metrics['r2_score']:.4f}")
    print(f"MAE:       ${metrics['mae']:,.2f}")
    print(f"MSE:       {metrics['mse']:,.2f}")

    # 5. Visualizations (test_df has years_experience, education_level_encoded, age)
    test_df = X_test.copy()
    y_pred = model.predict(X_test)
    create_visualizations(test_df, y_pred, y_test.values)

    # 6. Save model and encoders using pickle
    model_data = {"model": model, "encoders": encoders}
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model_data, f)
    print(f"\nModel saved to {MODEL_PATH}")

    # 7. Demo prediction
    pred = predict_salary(5, "Bachelor's", 30, model, encoders)
    print(f"\nDemo: predict_salary(5, \"Bachelor's\", 30) = ${pred:,.2f}")


if __name__ == "__main__":
    main()
