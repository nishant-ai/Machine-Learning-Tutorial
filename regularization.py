# Import Libraries
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.datasets import load_diabetes

from sklearn.linear_model import LinearRegression, Lasso, Ridge
from sklearn.model_selection import train_test_split

from sklearn.metrics import mean_squared_error, r2_score

from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

diabetes = load_diabetes()

X, y = diabetes.data, diabetes.target
feature_names = diabetes.feature_names

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

model_linear = LinearRegression()

# L2 Regularization (Ridge)
alpha_ridge = 1.0  # Common starting point for L2
model_ridge = Ridge(alpha=alpha_ridge)


# L1 Regularization (Lasso)
alpha_lasso = 0.1  # A value to promote sparsity in this dataset
model_lasso = Lasso(alpha=alpha_lasso, max_iter=10000)

models = {
    "Linear Regression (No Reg)": model_linear,
    f"Ridge Regression (L2, α={alpha_ridge})": model_ridge,
    f"Lasso Regression (L1, α={alpha_lasso})": model_lasso
}

results = []
coef_df = pd.DataFrame(index=feature_names)

print("--- Training and Evaluation ---")
for name, model in models.items():
    # 1. Train the model
    model.fit(X_train, y_train)

    # 2. Predict and Evaluate
    y_train_pred = model.predict(X_train)
    y_test_pred = model.predict(X_test)
    
    train_r2 = r2_score(y_train, y_train_pred)
    test_r2 = r2_score(y_test, y_test_pred)

    # 3. Store Coefficients
    # LinearRegression and Ridge/Lasso models have a 'coef_' attribute
    coef_df[name] = model.coef_
    
    # 4. Store Metrics
    results.append({
        'Model': name,
        'Train R2': train_r2,
        'Test R2': test_r2,
        'Generalization Gap (Train - Test)': train_r2 - test_r2
    })
    
    print(f"\n{name}:")
    print(f"  R2 Train/Test: {train_r2:.3f} / {test_r2:.3f}")
    print(f"  Generalization Gap: {train_r2 - test_r2:.3f}")


print("\n" + "="*50)
print("             Model Performance Summary")
print("="*50)
results_df = pd.DataFrame(results).set_index('Model')
print(results_df)

print("\n" + "="*50)
print("     Model Coefficient Comparison (Weight Magnitude)")
print("="*50)

# Round the coefficients for cleaner output
coef_df_rounded = coef_df.T.round(1)
print(coef_df_rounded)

fig, ax = plt.subplots(figsize=(12, 6))

# Plot the coefficients side-by-side
coef_df.T.plot(kind='bar', ax=ax, legend=False)

# Add line for zero coefficient
ax.axhline(0, color='grey', linestyle='--', linewidth=0.8)

ax.set_title("Coefficient Magnitudes Across Different Regression Models")
ax.set_xlabel("Regression Model")
ax.set_ylabel("Coefficient Value (Weight)")
ax.set_xticklabels(coef_df.columns, rotation=0)

# Highlight Lasso's zero coefficients
for rect in ax.patches:
    if rect.get_x() > 1.5 and abs(rect.get_height()) < 0.1: # Check for Lasso bars near zero
        rect.set_color('red')

plt.tight_layout()
plt.show()