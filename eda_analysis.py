"""
Task 2: Exploratory Data Analysis (EDA) on Titanic Dataset
AI & ML Internship

This script performs comprehensive exploratory data analysis including:
- Summary statistics
- Data visualization (histograms, boxplots, pairplots, correlation matrix)
- Pattern and anomaly detection
- Feature-level insights
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Set styling for better visualizations
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

# Load the dataset
print("=" * 80)
print("TITANIC DATASET - EXPLORATORY DATA ANALYSIS")
print("=" * 80)

df = pd.read_csv('titanic.csv')

# ============================================================================
# 1. BASIC INFORMATION ABOUT THE DATASET
# ============================================================================
print("\n" + "=" * 80)
print("1. DATASET OVERVIEW")
print("=" * 80)

print(f"\nDataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
print("\nFirst 5 rows:")
print(df.head())

print("\n\nColumn Information:")
print(df.info())

print("\n\nColumn Names and Data Types:")
for col in df.columns:
    print(f"  {col}: {df[col].dtype}")

# ============================================================================
# 2. SUMMARY STATISTICS
# ============================================================================
print("\n" + "=" * 80)
print("2. SUMMARY STATISTICS")
print("=" * 80)

print("\n--- Numerical Features Statistics ---")
print(df.describe())

print("\n--- Categorical Features Statistics ---")
print(df.describe(include=['object']))

# Additional statistics
print("\n--- Central Tendency and Spread ---")
numeric_cols = df.select_dtypes(include=[np.number]).columns
for col in numeric_cols:
    print(f"\n{col}:")
    print(f"  Mean:     {df[col].mean():.2f}")
    print(f"  Median:   {df[col].median():.2f}")
    print(f"  Std Dev:  {df[col].std():.2f}")
    print(f"  Variance: {df[col].var():.2f}")
    print(f"  Min:      {df[col].min():.2f}")
    print(f"  Max:      {df[col].max():.2f}")
    print(f"  Range:    {df[col].max() - df[col].min():.2f}")

# ============================================================================
# 3. MISSING VALUES ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("3. MISSING VALUES ANALYSIS")
print("=" * 80)

missing_data = pd.DataFrame({
    'Column': df.columns,
    'Missing_Count': df.isnull().sum(),
    'Missing_Percentage': (df.isnull().sum() / len(df) * 100).round(2)
})
missing_data = missing_data[missing_data['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)
print("\nMissing Values Summary:")
print(missing_data)

# Visualize missing data
plt.figure(figsize=(10, 6))
missing_data.plot(x='Column', y='Missing_Percentage', kind='bar', legend=False)
plt.title('Percentage of Missing Values by Column', fontsize=16, fontweight='bold')
plt.xlabel('Column', fontsize=12)
plt.ylabel('Missing Percentage (%)', fontsize=12)
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('missing_values.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: missing_values.png")
plt.close()

# ============================================================================
# 4. UNIVARIATE ANALYSIS - NUMERICAL FEATURES
# ============================================================================
print("\n" + "=" * 80)
print("4. UNIVARIATE ANALYSIS - NUMERICAL FEATURES")
print("=" * 80)

# Select numerical columns for analysis
numerical_features = ['Age', 'Fare', 'SibSp', 'Parch']

# Create histograms
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Distribution of Numerical Features (Histograms)', fontsize=16, fontweight='bold')

for idx, col in enumerate(numerical_features):
    ax = axes[idx // 2, idx % 2]
    df[col].dropna().hist(bins=30, ax=ax, edgecolor='black', alpha=0.7)
    ax.set_title(f'{col} Distribution', fontsize=12, fontweight='bold')
    ax.set_xlabel(col, fontsize=10)
    ax.set_ylabel('Frequency', fontsize=10)
    ax.axvline(df[col].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df[col].mean():.2f}')
    ax.axvline(df[col].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df[col].median():.2f}')
    ax.legend()

plt.tight_layout()
plt.savefig('histograms.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: histograms.png")
plt.close()

# Create boxplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Boxplots for Numerical Features (Outlier Detection)', fontsize=16, fontweight='bold')

for idx, col in enumerate(numerical_features):
    ax = axes[idx // 2, idx % 2]
    df.boxplot(column=col, ax=ax, patch_artist=True)
    ax.set_title(f'{col} Boxplot', fontsize=12, fontweight='bold')
    ax.set_ylabel(col, fontsize=10)

plt.tight_layout()
plt.savefig('boxplots.png', dpi=300, bbox_inches='tight')
print("✓ Saved: boxplots.png")
plt.close()

# ============================================================================
# 5. SKEWNESS DETECTION
# ============================================================================
print("\n" + "=" * 80)
print("5. SKEWNESS ANALYSIS")
print("=" * 80)

print("\nSkewness values for numerical features:")
for col in numerical_features:
    skewness = df[col].skew()
    print(f"  {col}: {skewness:.3f}", end="")
    if abs(skewness) < 0.5:
        print(" (Fairly Symmetrical)")
    elif abs(skewness) < 1:
        print(" (Moderately Skewed)")
    else:
        print(" (Highly Skewed)")

# ============================================================================
# 6. CATEGORICAL FEATURES ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("6. CATEGORICAL FEATURES ANALYSIS")
print("=" * 80)

categorical_features = ['Survived', 'Pclass', 'Sex', 'Embarked']

for col in categorical_features:
    print(f"\n--- {col} Distribution ---")
    print(df[col].value_counts())
    print(f"\nPercentage Distribution:")
    print(df[col].value_counts(normalize=True) * 100)

# Visualize categorical features
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Distribution of Categorical Features', fontsize=16, fontweight='bold')

for idx, col in enumerate(categorical_features):
    ax = axes[idx // 2, idx % 2]
    df[col].value_counts().plot(kind='bar', ax=ax, edgecolor='black', alpha=0.7)
    ax.set_title(f'{col} Distribution', fontsize=12, fontweight='bold')
    ax.set_xlabel(col, fontsize=10)
    ax.set_ylabel('Count', fontsize=10)
    ax.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for container in ax.containers:
        ax.bar_label(container)

plt.tight_layout()
plt.savefig('categorical_distributions.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: categorical_distributions.png")
plt.close()

# ============================================================================
# 7. BIVARIATE ANALYSIS - SURVIVAL RELATIONSHIPS
# ============================================================================
print("\n" + "=" * 80)
print("7. BIVARIATE ANALYSIS - SURVIVAL RELATIONSHIPS")
print("=" * 80)

# Survival rate by different features
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle('Survival Analysis by Different Features', fontsize=16, fontweight='bold')

# Survival by Class
survival_by_class = df.groupby('Pclass')['Survived'].mean()
print("\nSurvival Rate by Class:")
print(survival_by_class)
survival_by_class.plot(kind='bar', ax=axes[0, 0], edgecolor='black', alpha=0.7)
axes[0, 0].set_title('Survival Rate by Passenger Class', fontweight='bold')
axes[0, 0].set_ylabel('Survival Rate')
axes[0, 0].set_xlabel('Class')

# Survival by Sex
survival_by_sex = df.groupby('Sex')['Survived'].mean()
print("\nSurvival Rate by Sex:")
print(survival_by_sex)
survival_by_sex.plot(kind='bar', ax=axes[0, 1], edgecolor='black', alpha=0.7, color=['skyblue', 'pink'])
axes[0, 1].set_title('Survival Rate by Sex', fontweight='bold')
axes[0, 1].set_ylabel('Survival Rate')
axes[0, 1].set_xlabel('Sex')

# Survival by Embarked
survival_by_embarked = df.groupby('Embarked')['Survived'].mean()
print("\nSurvival Rate by Embarked Port:")
print(survival_by_embarked)
survival_by_embarked.plot(kind='bar', ax=axes[0, 2], edgecolor='black', alpha=0.7)
axes[0, 2].set_title('Survival Rate by Embarkation Port', fontweight='bold')
axes[0, 2].set_ylabel('Survival Rate')
axes[0, 2].set_xlabel('Port')

# Age distribution by Survival
df[df['Survived']==0]['Age'].dropna().hist(bins=30, ax=axes[1, 0], alpha=0.5, label='Not Survived', edgecolor='black')
df[df['Survived']==1]['Age'].dropna().hist(bins=30, ax=axes[1, 0], alpha=0.5, label='Survived', edgecolor='black')
axes[1, 0].set_title('Age Distribution by Survival', fontweight='bold')
axes[1, 0].set_xlabel('Age')
axes[1, 0].set_ylabel('Frequency')
axes[1, 0].legend()

# Fare distribution by Survival
df[df['Survived']==0]['Fare'].dropna().hist(bins=30, ax=axes[1, 1], alpha=0.5, label='Not Survived', edgecolor='black')
df[df['Survived']==1]['Fare'].dropna().hist(bins=30, ax=axes[1, 1], alpha=0.5, label='Survived', edgecolor='black')
axes[1, 1].set_title('Fare Distribution by Survival', fontweight='bold')
axes[1, 1].set_xlabel('Fare')
axes[1, 1].set_ylabel('Frequency')
axes[1, 1].legend()

# Survival count
df['Survived'].value_counts().plot(kind='bar', ax=axes[1, 2], edgecolor='black', alpha=0.7)
axes[1, 2].set_title('Overall Survival Count', fontweight='bold')
axes[1, 2].set_ylabel('Count')
axes[1, 2].set_xlabel('Survived (0=No, 1=Yes)')
axes[1, 2].set_xticklabels(['Not Survived', 'Survived'], rotation=45)

plt.tight_layout()
plt.savefig('survival_analysis.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: survival_analysis.png")
plt.close()

# ============================================================================
# 8. CORRELATION ANALYSIS
# ============================================================================
print("\n" + "=" * 80)
print("8. CORRELATION ANALYSIS")
print("=" * 80)

# Calculate correlation matrix
correlation_matrix = df[['Survived', 'Pclass', 'Age', 'SibSp', 'Parch', 'Fare']].corr()
print("\nCorrelation Matrix:")
print(correlation_matrix)

# Visualize correlation matrix
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, cbar_kws={"shrink": 0.8}, fmt='.2f')
plt.title('Correlation Matrix - Numerical Features', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('correlation_matrix.png', dpi=300, bbox_inches='tight')
print("\n✓ Saved: correlation_matrix.png")
plt.close()

# Identify strong correlations
print("\n--- Strong Correlations (|r| > 0.3) ---")
for i in range(len(correlation_matrix.columns)):
    for j in range(i+1, len(correlation_matrix.columns)):
        if abs(correlation_matrix.iloc[i, j]) > 0.3:
            print(f"  {correlation_matrix.columns[i]} ↔ {correlation_matrix.columns[j]}: {correlation_matrix.iloc[i, j]:.3f}")

# ============================================================================
# 9. MULTICOLLINEARITY CHECK
# ============================================================================
print("\n" + "=" * 80)
print("9. MULTICOLLINEARITY ANALYSIS")
print("=" * 80)

print("\nChecking for multicollinearity among numerical features...")
print("(High correlation between independent variables: |r| > 0.7)")

high_corr = []
for i in range(len(correlation_matrix.columns)):
    for j in range(i+1, len(correlation_matrix.columns)):
        if abs(correlation_matrix.iloc[i, j]) > 0.7 and correlation_matrix.columns[i] != 'Survived':
            high_corr.append((correlation_matrix.columns[i], correlation_matrix.columns[j], correlation_matrix.iloc[i, j]))

if high_corr:
    print("\nHigh correlations detected:")
    for feat1, feat2, corr_val in high_corr:
        print(f"  {feat1} ↔ {feat2}: {corr_val:.3f}")
else:
    print("\nNo significant multicollinearity detected (all |r| < 0.7)")

# ============================================================================
# 10. PAIRPLOT FOR FEATURE RELATIONSHIPS
# ============================================================================
print("\n" + "=" * 80)
print("10. PAIRPLOT - FEATURE RELATIONSHIPS")
print("=" * 80)

print("\nGenerating pairplot for feature relationships...")
pairplot_data = df[['Survived', 'Pclass', 'Age', 'Fare', 'SibSp', 'Parch']].dropna()
sns.pairplot(pairplot_data, hue='Survived', diag_kind='kde', palette='husl', 
             plot_kws={'alpha': 0.6}, diag_kws={'alpha': 0.7})
plt.suptitle('Pairplot - Feature Relationships by Survival', y=1.02, fontsize=16, fontweight='bold')
plt.savefig('pairplot.png', dpi=300, bbox_inches='tight')
print("✓ Saved: pairplot.png")
plt.close()

# ============================================================================
# 11. OUTLIER DETECTION
# ============================================================================
print("\n" + "=" * 80)
print("11. OUTLIER DETECTION")
print("=" * 80)

print("\nIdentifying outliers using IQR method...")
for col in numerical_features:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)][col]
    outlier_count = len(outliers)
    outlier_percentage = (outlier_count / len(df[col].dropna())) * 100
    
    print(f"\n{col}:")
    print(f"  Q1: {Q1:.2f}, Q3: {Q3:.2f}, IQR: {IQR:.2f}")
    print(f"  Lower Bound: {lower_bound:.2f}, Upper Bound: {upper_bound:.2f}")
    print(f"  Outliers: {outlier_count} ({outlier_percentage:.2f}%)")

# ============================================================================
# 12. KEY INSIGHTS AND PATTERNS
# ============================================================================
print("\n" + "=" * 80)
print("12. KEY INSIGHTS AND PATTERNS")
print("=" * 80)

print("\n--- PATTERNS AND TRENDS IDENTIFIED ---")

# 1. Survival Rate
overall_survival_rate = df['Survived'].mean() * 100
print(f"\n1. Overall Survival Rate: {overall_survival_rate:.2f}%")
print(f"   - {df['Survived'].sum()} passengers survived out of {len(df)}")

# 2. Gender Impact
male_survival = df[df['Sex']=='male']['Survived'].mean() * 100
female_survival = df[df['Sex']=='female']['Survived'].mean() * 100
print(f"\n2. Gender had a STRONG impact on survival:")
print(f"   - Female survival rate: {female_survival:.2f}%")
print(f"   - Male survival rate: {male_survival:.2f}%")
print(f"   - Females were {female_survival/male_survival:.2f}x more likely to survive")

# 3. Class Impact
class_survival = df.groupby('Pclass')['Survived'].mean() * 100
print(f"\n3. Passenger Class showed clear survival patterns:")
for pclass, rate in class_survival.items():
    print(f"   - Class {pclass}: {rate:.2f}% survival rate")

# 4. Age Analysis
children = df[df['Age'] <= 18]
adults = df[df['Age'] > 18]
child_survival = children['Survived'].mean() * 100
adult_survival = adults['Survived'].mean() * 100
print(f"\n4. Age Factor:")
print(f"   - Children (≤18): {child_survival:.2f}% survival rate")
print(f"   - Adults (>18): {adult_survival:.2f}% survival rate")

# 5. Family Size
df['FamilySize'] = df['SibSp'] + df['Parch'] + 1
family_survival = df.groupby('FamilySize')['Survived'].mean()
print(f"\n5. Family Size Effect:")
print(f"   - Average passengers: {df['FamilySize'].mean():.2f} family members")
print(f"   - Best survival: Family size {family_survival.idxmax()} ({family_survival.max()*100:.2f}%)")
print(f"   - Worst survival: Family size {family_survival.idxmin()} ({family_survival.min()*100:.2f}%)")

# 6. Fare Analysis
high_fare = df[df['Fare'] > df['Fare'].quantile(0.75)]
low_fare = df[df['Fare'] <= df['Fare'].quantile(0.25)]
high_fare_survival = high_fare['Survived'].mean() * 100
low_fare_survival = low_fare['Survived'].mean() * 100
print(f"\n6. Fare (Economic Status):")
print(f"   - High fare passengers (top 25%): {high_fare_survival:.2f}% survival")
print(f"   - Low fare passengers (bottom 25%): {low_fare_survival:.2f}% survival")

# 7. Port of Embarkation
port_names = {'C': 'Cherbourg', 'Q': 'Queenstown', 'S': 'Southampton'}
port_survival = df.groupby('Embarked')['Survived'].mean() * 100
print(f"\n7. Port of Embarkation:")
for port, rate in port_survival.items():
    if pd.notna(port):
        print(f"   - {port_names.get(port, port)}: {rate:.2f}% survival rate")

# ============================================================================
# 13. ANOMALIES AND INTERESTING FINDINGS
# ============================================================================
print("\n" + "=" * 80)
print("13. ANOMALIES AND INTERESTING FINDINGS")
print("=" * 80)

print("\n--- ANOMALIES DETECTED ---")

# 1. Missing Age data
missing_age_pct = (df['Age'].isnull().sum() / len(df)) * 100
print(f"\n1. Missing Age Data: {missing_age_pct:.2f}% of records")
print("   → This is significant and may require imputation")

# 2. High Fare outliers
max_fare = df['Fare'].max()
max_fare_passenger = df[df['Fare'] == max_fare][['Name', 'Fare', 'Survived', 'Pclass']]
print(f"\n2. Extreme Fare Values:")
print(f"   - Maximum fare: ${max_fare:.2f}")
print(f"   - This passenger was in Class {max_fare_passenger['Pclass'].values[0]} and {'survived' if max_fare_passenger['Survived'].values[0] == 1 else 'did not survive'}")

# 3. Age range
print(f"\n3. Age Range:")
print(f"   - Youngest passenger: {df['Age'].min():.1f} years")
print(f"   - Oldest passenger: {df['Age'].max():.1f} years")
print(f"   - Range: {df['Age'].max() - df['Age'].min():.1f} years")

# 4. Cabin information
cabin_missing_pct = (df['Cabin'].isnull().sum() / len(df)) * 100
print(f"\n4. Cabin Information: {cabin_missing_pct:.2f}% missing")
print("   → Most passengers don't have cabin information recorded")

# 5. Zero fare passengers
zero_fare_count = len(df[df['Fare'] == 0])
print(f"\n5. Zero Fare Passengers: {zero_fare_count} passengers")
if zero_fare_count > 0:
    zero_fare_survival = df[df['Fare'] == 0]['Survived'].mean() * 100
    print(f"   - Survival rate: {zero_fare_survival:.2f}%")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE!")
print("=" * 80)
print("\nAll visualizations have been saved:")
print("  ✓ missing_values.png")
print("  ✓ histograms.png")
print("  ✓ boxplots.png")
print("  ✓ categorical_distributions.png")
print("  ✓ survival_analysis.png")
print("  ✓ correlation_matrix.png")
print("  ✓ pairplot.png")
print("\n" + "=" * 80)
