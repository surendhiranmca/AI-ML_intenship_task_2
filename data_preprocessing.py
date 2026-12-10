"""
Data Cleaning & Preprocessing - Titanic Dataset
AI & ML Internship - Task 1

This script performs comprehensive data cleaning and preprocessing on the Titanic dataset.
Steps:
1. Import and explore the dataset
2. Handle missing values
3. Encode categorical features
4. Normalize/standardize numerical features
5. Detect and handle outliers
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 6)

print("="*80)
print("DATA CLEANING & PREPROCESSING - TITANIC DATASET")
print("="*80)

# ============================================================================
# STEP 1: IMPORT AND EXPLORE THE DATASET
# ============================================================================
print("\n[STEP 1] Loading and Exploring the Dataset...")
print("-"*80)

# Load the dataset
df = pd.read_csv('data/titanic.csv')

print("\n1.1 Dataset Shape:")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")

print("\n1.2 First 5 Rows:")
print(df.head())

print("\n1.3 Dataset Info:")
print(df.info())

print("\n1.4 Statistical Summary:")
print(df.describe())

print("\n1.5 Column Names and Data Types:")
for col in df.columns:
    print(f"  - {col}: {df[col].dtype}")

print("\n1.6 Missing Values Count:")
missing_values = df.isnull().sum()
missing_percent = (missing_values / len(df)) * 100
missing_df = pd.DataFrame({
    'Column': missing_values.index,
    'Missing_Count': missing_values.values,
    'Missing_Percentage': missing_percent.values
})
missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)
print(missing_df.to_string(index=False))

# Visualize missing data
plt.figure(figsize=(10, 6))
missing_data = df.isnull().sum().sort_values(ascending=False)
missing_data = missing_data[missing_data > 0]
if len(missing_data) > 0:
    plt.bar(range(len(missing_data)), missing_data.values)
    plt.xticks(range(len(missing_data)), missing_data.index, rotation=45, ha='right')
    plt.ylabel('Number of Missing Values')
    plt.title('Missing Values by Column')
    plt.tight_layout()
    plt.savefig('visualizations/missing_values.png', dpi=300, bbox_inches='tight')
    print("\n✓ Saved: visualizations/missing_values.png")
    plt.close()

# ============================================================================
# STEP 2: HANDLE MISSING VALUES
# ============================================================================
print("\n[STEP 2] Handling Missing Values...")
print("-"*80)

# Create a copy for preprocessing
df_cleaned = df.copy()

# 2.1 Handle 'Age' - Use median imputation
print("\n2.1 Handling 'Age' column (Median Imputation):")
age_median = df_cleaned['Age'].median()
print(f"  - Original missing values: {df_cleaned['Age'].isnull().sum()}")
print(f"  - Median age: {age_median:.2f}")
df_cleaned['Age'].fillna(age_median, inplace=True)
print(f"  - After imputation: {df_cleaned['Age'].isnull().sum()}")

# 2.2 Handle 'Embarked' - Use mode imputation
if 'Embarked' in df_cleaned.columns:
    print("\n2.2 Handling 'Embarked' column (Mode Imputation):")
    embarked_mode = df_cleaned['Embarked'].mode()[0]
    print(f"  - Original missing values: {df_cleaned['Embarked'].isnull().sum()}")
    print(f"  - Most common value: {embarked_mode}")
    df_cleaned['Embarked'].fillna(embarked_mode, inplace=True)
    print(f"  - After imputation: {df_cleaned['Embarked'].isnull().sum()}")

# 2.3 Handle 'Cabin' - Drop due to too many missing values
if 'Cabin' in df_cleaned.columns:
    print("\n2.3 Handling 'Cabin' column:")
    cabin_missing_pct = (df_cleaned['Cabin'].isnull().sum() / len(df_cleaned)) * 100
    print(f"  - Missing percentage: {cabin_missing_pct:.2f}%")
    print(f"  - Decision: Dropping column (too many missing values)")
    df_cleaned.drop('Cabin', axis=1, inplace=True)

# 2.4 Handle 'Fare' if has missing values
if df_cleaned['Fare'].isnull().sum() > 0:
    print("\n2.4 Handling 'Fare' column (Median Imputation):")
    fare_median = df_cleaned['Fare'].median()
    print(f"  - Original missing values: {df_cleaned['Fare'].isnull().sum()}")
    print(f"  - Median fare: {fare_median:.2f}")
    df_cleaned['Fare'].fillna(fare_median, inplace=True)
    print(f"  - After imputation: {df_cleaned['Fare'].isnull().sum()}")

# Drop rows with any remaining missing values in critical columns
print("\n2.5 Checking for any remaining missing values:")
remaining_missing = df_cleaned.isnull().sum().sum()
print(f"  - Total missing values: {remaining_missing}")

if remaining_missing > 0:
    print("  - Dropping rows with remaining missing values")
    df_cleaned.dropna(inplace=True)
    print(f"  - Rows after dropping: {len(df_cleaned)}")

print("\n✓ Missing value handling complete!")

# ============================================================================
# STEP 3: ENCODE CATEGORICAL FEATURES
# ============================================================================
print("\n[STEP 3] Encoding Categorical Features...")
print("-"*80)

# Identify categorical columns
categorical_cols = df_cleaned.select_dtypes(include=['object']).columns.tolist()
print(f"\nCategorical columns found: {categorical_cols}")

# 3.1 Label Encoding for binary/ordinal features
print("\n3.1 Label Encoding for 'Sex':")
if 'Sex' in df_cleaned.columns:
    le_sex = LabelEncoder()
    df_cleaned['Sex_Encoded'] = le_sex.fit_transform(df_cleaned['Sex'])
    print(f"  - Original values: {df_cleaned['Sex'].unique()}")
    print(f"  - Encoded values: {df_cleaned['Sex_Encoded'].unique()}")
    print(f"  - Mapping: {dict(zip(le_sex.classes_, le_sex.transform(le_sex.classes_)))}")

# 3.2 One-Hot Encoding for nominal features with multiple categories
print("\n3.2 One-Hot Encoding for 'Embarked':")
if 'Embarked' in df_cleaned.columns:
    print(f"  - Original values: {df_cleaned['Embarked'].unique()}")
    embarked_dummies = pd.get_dummies(df_cleaned['Embarked'], prefix='Embarked', drop_first=True)
    df_cleaned = pd.concat([df_cleaned, embarked_dummies], axis=1)
    print(f"  - New columns created: {list(embarked_dummies.columns)}")

# 3.3 Handle 'Name' and 'Ticket' - Extract features or drop
print("\n3.3 Handling 'Name' column:")
if 'Name' in df_cleaned.columns:
    # Extract title from name
    df_cleaned['Title'] = df_cleaned['Name'].str.extract(r' ([A-Za-z]+)\.', expand=False)
    print(f"  - Extracted titles: {df_cleaned['Title'].value_counts().to_dict()}")
    
    # Group rare titles
    title_counts = df_cleaned['Title'].value_counts()
    rare_titles = title_counts[title_counts < 10].index
    df_cleaned['Title'] = df_cleaned['Title'].replace(rare_titles, 'Rare')
    
    # Encode titles
    le_title = LabelEncoder()
    df_cleaned['Title_Encoded'] = le_title.fit_transform(df_cleaned['Title'])
    print(f"  - Final titles: {df_cleaned['Title'].unique()}")
    print(f"  - Dropping original 'Name' column")

# Drop original categorical columns that have been encoded
columns_to_drop = ['Name', 'Ticket', 'PassengerId']
existing_cols_to_drop = [col for col in columns_to_drop if col in df_cleaned.columns]
if existing_cols_to_drop:
    print(f"\n3.4 Dropping non-essential columns: {existing_cols_to_drop}")
    df_cleaned.drop(existing_cols_to_drop, axis=1, inplace=True)

print("\n✓ Categorical encoding complete!")
print(f"\nDataset shape after encoding: {df_cleaned.shape}")

# ============================================================================
# STEP 4: NORMALIZE/STANDARDIZE NUMERICAL FEATURES
# ============================================================================
print("\n[STEP 4] Normalizing/Standardizing Numerical Features...")
print("-"*80)

# Select numerical columns for scaling (exclude encoded columns and target)
numerical_cols = ['Age', 'Fare', 'SibSp', 'Parch']
numerical_cols = [col for col in numerical_cols if col in df_cleaned.columns]

print(f"\nNumerical columns to scale: {numerical_cols}")

# Display statistics before scaling
print("\n4.1 Statistics BEFORE Scaling:")
print(df_cleaned[numerical_cols].describe())

# Standardization using StandardScaler (mean=0, std=1)
scaler = StandardScaler()
df_cleaned[numerical_cols] = scaler.fit_transform(df_cleaned[numerical_cols])

print("\n4.2 Statistics AFTER Scaling (Standardization):")
print(df_cleaned[numerical_cols].describe())

# Visualize distributions before and after
fig, axes = plt.subplots(2, len(numerical_cols), figsize=(15, 8))
fig.suptitle('Feature Distributions: Before and After Standardization', fontsize=16)

# Original data
df_original = df.copy()
for col in numerical_cols:
    if col in df_original.columns:
        df_original[col].fillna(df_original[col].median(), inplace=True)

for idx, col in enumerate(numerical_cols):
    # Before scaling
    axes[0, idx].hist(df_original[col].dropna(), bins=30, edgecolor='black', alpha=0.7)
    axes[0, idx].set_title(f'{col} (Original)')
    axes[0, idx].set_xlabel('Value')
    axes[0, idx].set_ylabel('Frequency')
    
    # After scaling
    axes[1, idx].hist(df_cleaned[col], bins=30, edgecolor='black', alpha=0.7, color='green')
    axes[1, idx].set_title(f'{col} (Standardized)')
    axes[1, idx].set_xlabel('Value')
    axes[1, idx].set_ylabel('Frequency')

plt.tight_layout()
plt.savefig('visualizations/feature_scaling.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: visualizations/feature_scaling.png")
plt.close()

print("\n✓ Feature scaling complete!")

# ============================================================================
# STEP 5: DETECT AND HANDLE OUTLIERS
# ============================================================================
print("\n[STEP 5] Detecting and Handling Outliers...")
print("-"*80)

# 5.1 Visualize outliers using boxplots (before removal)
print("\n5.1 Creating boxplots to visualize outliers...")

fig, axes = plt.subplots(1, len(numerical_cols), figsize=(15, 5))
fig.suptitle('Boxplots for Outlier Detection (Standardized Data)', fontsize=16)

for idx, col in enumerate(numerical_cols):
    axes[idx].boxplot(df_cleaned[col].dropna())
    axes[idx].set_title(f'{col}')
    axes[idx].set_ylabel('Standardized Value')
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/outliers_boxplot.png', dpi=300, bbox_inches='tight')
print("✓ Saved: visualizations/outliers_boxplot.png")
plt.close()

# 5.2 Detect outliers using IQR method
print("\n5.2 Detecting outliers using IQR method:")

def detect_outliers_iqr(data, column):
    """Detect outliers using Interquartile Range method"""
    Q1 = data[column].quantile(0.25)
    Q3 = data[column].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    outliers = data[(data[column] < lower_bound) | (data[column] > upper_bound)]
    return outliers, lower_bound, upper_bound

# Store original length
original_length = len(df_cleaned)
outlier_summary = []

for col in numerical_cols:
    outliers, lower, upper = detect_outliers_iqr(df_cleaned, col)
    outlier_count = len(outliers)
    outlier_pct = (outlier_count / len(df_cleaned)) * 100
    
    outlier_summary.append({
        'Column': col,
        'Outliers': outlier_count,
        'Percentage': f'{outlier_pct:.2f}%',
        'Lower_Bound': f'{lower:.2f}',
        'Upper_Bound': f'{upper:.2f}'
    })
    
    print(f"\n  {col}:")
    print(f"    - Outliers detected: {outlier_count} ({outlier_pct:.2f}%)")
    print(f"    - Lower bound: {lower:.2f}")
    print(f"    - Upper bound: {upper:.2f}")

# 5.3 Remove outliers
print("\n5.3 Removing outliers:")
print(f"  - Original dataset size: {original_length}")

# Remove outliers for each numerical column
for col in numerical_cols:
    Q1 = df_cleaned[col].quantile(0.25)
    Q3 = df_cleaned[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    df_cleaned = df_cleaned[(df_cleaned[col] >= lower_bound) & (df_cleaned[col] <= upper_bound)]

print(f"  - Dataset size after outlier removal: {len(df_cleaned)}")
print(f"  - Rows removed: {original_length - len(df_cleaned)}")

# 5.4 Visualize after outlier removal
fig, axes = plt.subplots(1, len(numerical_cols), figsize=(15, 5))
fig.suptitle('Boxplots After Outlier Removal', fontsize=16)

for idx, col in enumerate(numerical_cols):
    axes[idx].boxplot(df_cleaned[col].dropna())
    axes[idx].set_title(f'{col}')
    axes[idx].set_ylabel('Standardized Value')
    axes[idx].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('visualizations/outliers_after_removal.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: visualizations/outliers_after_removal.png")
plt.close()

print("\n✓ Outlier handling complete!")

# ============================================================================
# FINAL RESULTS
# ============================================================================
print("\n" + "="*80)
print("FINAL RESULTS - CLEANED & PREPROCESSED DATASET")
print("="*80)

print(f"\nFinal Dataset Shape: {df_cleaned.shape}")
print(f"  - Rows: {df_cleaned.shape[0]}")
print(f"  - Columns: {df_cleaned.shape[1]}")

print("\nFinal Columns:")
for col in df_cleaned.columns:
    print(f"  - {col}: {df_cleaned[col].dtype}")

print("\nMissing Values Check:")
final_missing = df_cleaned.isnull().sum()
if final_missing.sum() == 0:
    print("  ✓ No missing values!")
else:
    print(final_missing[final_missing > 0])

print("\nSample of Cleaned Data:")
print(df_cleaned.head(10))

# Save the cleaned dataset
df_cleaned.to_csv('data/titanic_cleaned.csv', index=False)
print("\n✓ Cleaned dataset saved to: data/titanic_cleaned.csv")

# Create correlation heatmap (only numeric columns)
print("\nGenerating correlation heatmap...")
plt.figure(figsize=(12, 10))
# Select only numeric columns for correlation
numeric_df = df_cleaned.select_dtypes(include=[np.number])
correlation_matrix = numeric_df.corr()
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
            center=0, square=True, linewidths=1)
plt.title('Correlation Heatmap of Features', fontsize=16, pad=20)
plt.tight_layout()
plt.savefig('visualizations/correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Saved: visualizations/correlation_heatmap.png")
plt.close()

print("\n" + "="*80)
print("DATA PREPROCESSING COMPLETED SUCCESSFULLY!")
print("="*80)
print("\nAll visualizations saved in 'visualizations/' folder:")
print("  1. missing_values.png")
print("  2. feature_scaling.png")
print("  3. outliers_boxplot.png")
print("  4. outliers_after_removal.png")
print("  5. correlation_heatmap.png")
print("\nCleaned dataset saved: data/titanic_cleaned.csv")
print("="*80)
