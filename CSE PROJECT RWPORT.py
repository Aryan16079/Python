# ==============================
# 1. IMPORT LIBRARIES
# ==============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

sns.set_style("darkgrid")
plt.rcParams['figure.figsize'] = (10, 6)

# ==============================
# 2. LOAD DATA
# ==============================

# SAME FOLDER me csv file rakho aur file ka exact naam likho
df = pd.read_csv("U.S._Chronic_Disease_Indicators.csv")

# ==============================
# 3. DATA CLEANING
# ==============================

# Numeric conversion
df['DataValue'] = pd.to_numeric(df['DataValue'], errors='coerce')
df = df.dropna(subset=['DataValue'])

# ==============================
# EDA SECTION
# ==============================

print("\n----- EDA SECTION -----")

print("\nDataset Shape:", df.shape)

print("\nColumns:\n", df.columns)

print("\nData Types:\n", df.dtypes)

print("\nMissing Values:\n", df.isnull().sum())

print("\nSummary Statistics:\n", df.describe())

# ==============================
# TOP STATES
# ==============================

print("\nStates in Data:")
print(df['LocationDesc'].unique())

# ==============================
# 4. BAR CHART
# ==============================

plt.figure(figsize=(12,6))
top_states = df['LocationDesc'].value_counts().head(10)

sns.barplot(x=top_states.index, y=top_states.values, hue=top_states.index, palette="viridis", legend=False)

plt.title("Top 10 States by Records")
plt.xlabel("State")
plt.ylabel("Count")
plt.xticks(rotation=45)
plt.show()

# ==============================
# 5. PIE CHART
# ==============================

plt.figure(figsize=(8,8))
top5 = df['LocationDesc'].value_counts().head(5)

plt.pie(top5.values, labels=top5.index, autopct='%1.1f%%')
plt.title("Top 5 States Share")
plt.show()

# ==============================
# 6. HISTOGRAM
# ==============================

plt.figure(figsize=(10,6))
sns.histplot(df['DataValue'], bins=30, kde=True)
plt.title("Distribution of Data Values")
plt.show()

# ==============================
# 7. BOXPLOT
# ==============================

plt.figure(figsize=(8,6))
sns.boxplot(y=df['DataValue'])
plt.title("Boxplot of Data Values")
plt.show()

# ==============================
# 8. HEATMAP
# ==============================

numeric_df = df.select_dtypes(include=np.number)

plt.figure(figsize=(10,8))
sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.show()

# ==============================
# 9. LINEAR REGRESSION
# ==============================

# If YearStart exists
if 'YearStart' in df.columns:

    X = df[['YearStart']]
    y = df['DataValue']

    valid = X.notnull().all(axis=1) & y.notnull()
    X = X[valid]
    y = y[valid]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print("\nModel Performance:")
    print("MSE:", mse)
    print("R2 Score:", r2)

    plt.figure(figsize=(10,6))
    plt.scatter(X_test, y_test, alpha=0.5, label="Actual")
    plt.plot(X_test, y_pred, color='red', label="Predicted")
    plt.legend()
    plt.title("Linear Regression")
    plt.xlabel("Year")
    plt.ylabel("DataValue")
    plt.show()

# ==============================
# END
# ==============================
