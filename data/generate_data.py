"""
Generate synthetic salary dataset for the salary prediction project.
Run this script to create salary_data.csv if it doesn't exist.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# Set seed for reproducibility
np.random.seed(42)


def generate_synthetic_salary_data(n_samples: int = 500) -> pd.DataFrame:
    """
    Generate synthetic salary dataset with realistic distributions.
    
    Features:
    - years_experience: 0-30 years
    - education_level: High School, Bachelor's, Master's, PhD
    - age: 22-65
    - job_title: optional categorical
    - salary: target variable (correlated with features)
    
    Returns:
        DataFrame with synthetic salary data
    """
    n = n_samples
    
    # Years of experience (skewed toward lower values)
    years_experience = np.random.exponential(5, n).astype(int)
    years_experience = np.clip(years_experience, 0, 30)
    
    # Education level with weights (more people with Bachelor's)
    education_levels = ["High School", "Bachelor's", "Master's", "PhD"]
    education_weights = [0.2, 0.5, 0.25, 0.05]
    education_level = np.random.choice(education_levels, n, p=education_weights)
    
    # Age (correlated with experience - older people tend to have more experience)
    base_age = 22 + years_experience + np.random.randint(-2, 5, n)
    age = np.clip(base_age, 22, 65)
    
    # Job titles (optional)
    job_titles = [
        "Software Engineer", "Data Scientist", "Project Manager",
        "Business Analyst", "Product Manager", "Marketing Manager",
        "HR Specialist", "Financial Analyst"
    ]
    job_title = np.random.choice(job_titles, n)
    
    # Salary: base + experience premium + education premium + age bonus + noise
    base_salary = 40000
    experience_premium = years_experience * 2500 + np.random.normal(0, 2000, n)
    education_multiplier = {
        "High School": 0.8,
        "Bachelor's": 1.0,
        "Master's": 1.25,
        "PhD": 1.5
    }
    edu_mult = np.array([education_multiplier[edu] for edu in education_level])
    age_bonus = (age - 30) * 200 + np.random.normal(0, 500, n)
    age_bonus = np.clip(age_bonus, -5000, 15000)
    
    salary = (
        base_salary * edu_mult + 
        experience_premium + 
        age_bonus + 
        np.random.normal(0, 5000, n)
    )
    salary = np.clip(salary, 25000, 250000)
    
    df = pd.DataFrame({
        "years_experience": years_experience,
        "education_level": education_level,
        "age": age,
        "job_title": job_title,
        "salary": salary.astype(int)
    })
    
    return df


def main():
    """Generate and save synthetic salary dataset."""
    data_dir = Path(__file__).parent
    output_path = data_dir / "salary_data.csv"
    
    print("Generating synthetic salary dataset...")
    df = generate_synthetic_salary_data(500)
    df.to_csv(output_path, index=False)
    print(f"Dataset saved to {output_path}")
    print(f"Shape: {df.shape}")
    print(df.head())


if __name__ == "__main__":
    main()
