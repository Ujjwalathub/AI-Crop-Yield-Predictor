import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score

# 1. Load and clean data
df = pd.read_csv(r"E:\archive\crop_yield.csv")
for col in ['Crop', 'Season', 'State']:
    if df[col].dtype == 'object':
        df[col] = df[col].str.strip()

X = df.drop(columns=['Yield', 'Production'])
y = df['Yield']

categorical_features = ['Crop', 'Season', 'State']
numerical_features = ['Crop_Year', 'Area', 'Annual_Rainfall', 'Fertilizer', 'Pesticide']

# 2. Build Preprocessor (sparse_output=False handles the error from before)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ])

# 3. Create Random Forest Pipeline
rf_model = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
pipeline = Pipeline(steps=[('preprocessor', preprocessor),
                           ('model', rf_model)])

# 4. Split Data and Train
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("Training Random Forest...")
pipeline.fit(X_train, y_train)

# 5. Predict and Evaluate
y_pred = pipeline.predict(X_test)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))
r2 = r2_score(y_test, y_pred)
print(f"Model Performance -> RMSE: {rmse:.2f} | R-squared: {r2:.4f}")

# 6. Extract Feature Importances
cat_encoder = pipeline.named_steps['preprocessor'].named_transformers_['cat']
cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)
feature_names = np.concatenate([numerical_features, cat_feature_names])

importances = pipeline.named_steps['model'].feature_importances_
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
importance_df = importance_df.sort_values(by='Importance', ascending=False).head(15)

# 7. Generate Visualizations
plt.figure(figsize=(16, 6))

# Plot A: Actual vs. Predicted Scatter
plt.subplot(1, 2, 1)
sns.scatterplot(x=y_test, y=y_pred, alpha=0.6, color='dodgerblue')
# Draw a perfect prediction line (1:1 line)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title('Random Forest: Actual vs. Predicted Yield')
plt.xlabel('Actual Yield')
plt.ylabel('Predicted Yield')
# Plot B: Feature Importance Bar Chart
plt.subplot(1, 2, 2)
sns.barplot(x='Importance', y='Feature', data=importance_df, hue='Feature', palette='viridis', legend=False)
plt.title('Top 15 Drivers of Crop Yield (Feature Importance)')
plt.xlabel('Relative Importance (Contribution to Prediction)')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()