# Interview Questions - Data Cleaning & Preprocessing

## AI & ML Internship - Task 1

This document provides comprehensive answers to the interview questions related to data preprocessing.

---

## 1. What are the different types of missing data?

There are three main types of missing data:

### a) MCAR - Missing Completely at Random
- **Definition:** The missingness has no relationship with any values in the dataset (observed or missing)
- **Example:** Survey responses lost due to random computer crashes
- **Handling:** Can be safely removed without introducing bias; imputation methods work well
- **Impact:** Minimal bias, mainly reduces statistical power

### b) MAR - Missing at Random
- **Definition:** The missingness is related to observed data but not the missing values themselves
- **Example:** Younger people are less likely to report income, but within age groups, missingness is random
- **Handling:** Use advanced imputation (regression, KNN) based on other variables
- **Impact:** Can introduce bias if not properly handled

### c) MNAR - Missing Not at Random
- **Definition:** The missingness is related to the actual missing values
- **Example:** People with higher incomes may refuse to report their salary
- **Handling:** Most challenging; may require domain knowledge or specialized models
- **Impact:** High risk of bias; simple methods may worsen the problem

**Key Insight:** Understanding the type of missingness helps choose the appropriate imputation strategy.

---

## 2. How do you handle categorical variables?

Categorical variables need to be converted to numerical format for machine learning algorithms. Here are the main techniques:

### a) Label Encoding
- **Use Case:** Binary or ordinal categorical variables
- **Method:** Assigns unique integer to each category
- **Example:** Sex → {Male: 1, Female: 0}
- **Pros:** Simple, memory efficient
- **Cons:** Creates false ordinal relationships in nominal data

### b) One-Hot Encoding
- **Use Case:** Nominal categorical variables with few unique values
- **Method:** Creates binary column for each category
- **Example:** Color → {Red: [1,0,0], Blue: [0,1,0], Green: [0,0,1]}
- **Pros:** No false relationships, works with any ML algorithm
- **Cons:** Increases dimensionality (curse of dimensionality)

### c) Target Encoding (Mean Encoding)
- **Use Case:** High-cardinality categorical features
- **Method:** Replaces category with mean of target variable
- **Pros:** Captures relationship with target, reduces dimensionality
- **Cons:** Risk of overfitting, requires cross-validation

### d) Frequency Encoding
- **Method:** Replaces category with its frequency in the dataset
- **Pros:** Simple, maintains cardinality information
- **Cons:** Different categories may have same frequency

### e) Binary Encoding
- **Use Case:** High-cardinality features (better than one-hot)
- **Method:** Converts to binary digits
- **Pros:** More memory efficient than one-hot
- **Cons:** Less interpretable

**Best Practice:** 
- Use **Label Encoding** for ordinal features (Low, Medium, High)
- Use **One-Hot Encoding** for nominal features with <10 categories
- Use **Target/Frequency Encoding** for high-cardinality features (>10 categories)

---

## 3. What is the difference between normalization and standardization?

Both techniques scale numerical features, but they work differently:

### Normalization (Min-Max Scaling)
- **Formula:** `X_normalized = (X - X_min) / (X_max - X_min)`
- **Result:** Values scaled to range [0, 1] (or custom range like [-1, 1])
- **Properties:**
  - Preserves shape of original distribution
  - Sensitive to outliers
  - Bounded values
- **Use Cases:**
  - Neural Networks (bounded activation functions)
  - Image processing (pixel values 0-255 → 0-1)
  - When you need bounded values
  - When distribution is not Gaussian

### Standardization (Z-score Normalization)
- **Formula:** `X_standardized = (X - μ) / σ`
  - μ = mean
  - σ = standard deviation
- **Result:** Values have mean=0 and standard deviation=1
- **Properties:**
  - Not bounded to specific range
  - Less sensitive to outliers
  - Centers data around zero
- **Use Cases:**
  - Linear Regression, Logistic Regression
  - Support Vector Machines (SVM)
  - K-Nearest Neighbors (KNN)
  - Principal Component Analysis (PCA)
  - When data follows Gaussian distribution

### Comparison Table

| Aspect | Normalization | Standardization |
|--------|--------------|-----------------|
| Range | [0, 1] or custom | Unbounded (typically -3 to +3) |
| Mean | Not necessarily 0 | Always 0 |
| Std Dev | Not necessarily 1 | Always 1 |
| Outlier Sensitivity | High | Lower |
| Distribution Assumption | None | Works best with Gaussian |
| Use in Deep Learning | Yes (input layer) | Yes (all types) |

**Practical Tip:** When in doubt, use **standardization** as it's more robust and works well with most ML algorithms.

---

## 4. How do you detect outliers?

There are multiple methods to detect outliers:

### a) Statistical Methods

#### 1. Interquartile Range (IQR) Method
- **Formula:**
  - Q1 = 25th percentile
  - Q3 = 75th percentile
  - IQR = Q3 - Q1
  - Lower Bound = Q1 - 1.5 × IQR
  - Upper Bound = Q3 + 1.5 × IQR
- **Pros:** Simple, works well for skewed data
- **Cons:** Assumes symmetric distribution

#### 2. Z-Score Method
- **Formula:** `z = (X - μ) / σ`
- **Rule:** Values with |z| > 3 are outliers
- **Pros:** Works well for normal distributions
- **Cons:** Sensitive to extreme outliers affecting mean and std

#### 3. Modified Z-Score (Robust)
- Uses **median** and **MAD** (Median Absolute Deviation)
- **Formula:** `Modified_Z = 0.6745 × (X - median) / MAD`
- **Pros:** More robust than regular Z-score
- **Cons:** Computationally more expensive

### b) Visualization Methods

#### 1. Box Plots
- Shows Q1, Q3, median, and outliers visually
- Points beyond whiskers are outliers
- **Best for:** Univariate analysis

#### 2. Scatter Plots
- Plots two variables against each other
- Outliers appear far from the cluster
- **Best for:** Bivariate analysis

#### 3. Histograms
- Shows distribution of values
- Outliers appear in extreme bins
- **Best for:** Understanding distribution shape

### c) Machine Learning Methods

#### 1. Isolation Forest
- Uses tree-based approach
- Isolates outliers with fewer splits
- **Pros:** Works with high-dimensional data
- **Cons:** May be overkill for simple cases

#### 2. Local Outlier Factor (LOF)
- Measures local deviation of density
- **Pros:** Detects local outliers
- **Cons:** Computationally expensive

#### 3. DBSCAN Clustering
- Points not belonging to any cluster are outliers
- **Pros:** Finds outliers in complex shapes
- **Cons:** Requires parameter tuning

### d) Domain-Specific Methods
- Use domain knowledge to set thresholds
- Example: Age > 120 is impossible for humans

**Practical Approach in Our Project:**
We used the **IQR method** combined with **box plots** because:
1. Easy to understand and implement
2. Works well with skewed distributions
3. Visual confirmation through plots
4. Standard practice in industry

---

## 5. Why is preprocessing important in ML?

Data preprocessing is crucial for successful machine learning. Here's why:

### 1. **Improves Model Accuracy**
- Clean data leads to better predictions
- Removes noise and inconsistencies
- Example: Removing outliers can improve regression model accuracy by 10-20%

### 2. **Enables Algorithm Compatibility**
- Many algorithms require numerical input
- Scaling ensures features contribute equally
- Example: KNN and SVM require scaled features

### 3. **Prevents Bias and Errors**
- Missing data handling prevents skewed results
- Proper sampling prevents class imbalance issues
- Example: Imputing missing values prevents model from learning biased patterns

### 4. **Reduces Training Time**
- Scaled features help algorithms converge faster
- Dimensionality reduction speeds up training
- Example: Standardized features can reduce training time by 50%+

### 5. **Improves Model Generalization**
- Outlier removal prevents overfitting
- Feature engineering creates meaningful patterns
- Example: Models trained on clean data perform better on unseen data

### 6. **Handles Real-World Data Issues**
- Raw data is rarely clean
- Addresses: duplicates, inconsistencies, errors, missing values
- Example: Real datasets often have 20-30% missing or erroneous data

### 7. **Feature Engineering Opportunities**
- Creates new meaningful features
- Extracts hidden patterns
- Example: Extracting "Title" from "Name" in Titanic dataset

### 8. **Enables Better Feature Selection**
- Correlation analysis identifies redundant features
- Variance analysis identifies low-information features
- Example: Removing highly correlated features improves interpretability

### Impact on Different Algorithms

| Algorithm | Most Important Preprocessing |
|-----------|------------------------------|
| Linear Regression | Scaling, outlier removal |
| Logistic Regression | Scaling, encoding |
| Decision Trees | Encoding (scaling not needed) |
| Random Forest | Encoding (scaling not needed) |
| SVM | Scaling (critical!) |
| KNN | Scaling (critical!), outlier removal |
| Neural Networks | Scaling, normalization |
| Naive Bayes | Encoding |

**Bottom Line:** "Garbage In, Garbage Out" - Quality preprocessing is 70-80% of the ML workflow!

---

## 6. What is one-hot encoding vs label encoding?

Both convert categorical data to numerical, but they work differently:

### Label Encoding

**Definition:** Assigns a unique integer to each category

**Example:**
```
Color: ['Red', 'Blue', 'Green', 'Red', 'Green']
Encoded: [0, 1, 2, 0, 2]
```

**Advantages:**
- Simple and fast
- Memory efficient (single column)
- Works well for ordinal data
- Required for tree-based models with ordinal features

**Disadvantages:**
- Creates false ordinal relationships
- Example: Model might think Blue (1) is "between" Red (0) and Green (2)
- Not suitable for nominal categorical features

**When to Use:**
- Ordinal features (Low=0, Medium=1, High=2)
- Binary features (Yes/No, Male/Female)
- Tree-based models (Decision Trees, Random Forest, XGBoost)
- When memory is constrained

### One-Hot Encoding

**Definition:** Creates binary columns for each category

**Example:**
```
Color: ['Red', 'Blue', 'Green']
Encoded:
  Color_Red  Color_Blue  Color_Green
      1          0           0        (Red)
      0          1           0        (Blue)
      0          0           1        (Green)
```

**Advantages:**
- No false ordinal relationships
- Each category is independent
- Works with all ML algorithms
- Interpretable results

**Disadvantages:**
- Increases dimensionality (curse of dimensionality)
- Memory intensive for high-cardinality features
- Example: 100 unique categories → 100 columns

**When to Use:**
- Nominal categorical features (Color, City, Product Type)
- Low to medium cardinality (<10-15 unique values)
- Linear models (Linear/Logistic Regression, SVM, Neural Networks)
- When interpretability is important

### Comparison Table

| Aspect | Label Encoding | One-Hot Encoding |
|--------|----------------|------------------|
| Output Columns | 1 | N (number of categories) |
| Memory Usage | Low | High |
| Ordinal Relationship | Creates (may be false) | None |
| Algorithm Compatibility | Tree-based | All (especially linear) |
| Interpretability | Lower | Higher |
| High Cardinality | Good | Poor (too many columns) |

### Best Practices

1. **Use Label Encoding when:**
   - Feature is ordinal (Education: High School < Bachelor < Master < PhD)
   - Using tree-based algorithms
   - Feature has high cardinality (>50 unique values)
   - Memory is limited

2. **Use One-Hot Encoding when:**
   - Feature is nominal (no inherent order)
   - Using linear models or neural networks
   - Feature has low cardinality (<10-15 unique values)
   - Accuracy is more important than memory

3. **Avoid One-Hot Encoding for:**
   - High-cardinality features (Country with 200 values)
   - Consider: Target Encoding, Frequency Encoding, or Embedding instead

### Example from Our Titanic Project

- **Sex (Binary):** Label Encoding → {Male: 1, Female: 0}
- **Embarked (3 values):** One-Hot Encoding → {Embarked_Q, Embarked_S, Embarked_C}
- **Title (5 values):** Label Encoding → {Mr: 2, Mrs: 3, Miss: 1, Master: 0, Rare: 4}

---

## 7. How do you handle data imbalance?

Data imbalance occurs when one class significantly outnumbers other classes, common in fraud detection, disease diagnosis, etc.

### Detection
- Calculate class distribution: `df['target'].value_counts()`
- Imbalance ratio > 1:3 indicates potential issue
- Severe imbalance: > 1:10

### Techniques to Handle Imbalance

#### 1. Resampling Methods

**a) Oversampling (Increase minority class)**
- **Random Oversampling:** Duplicate minority samples
- **SMOTE** (Synthetic Minority Over-sampling Technique):
  - Creates synthetic samples using KNN
  - Better than duplication (adds variety)
- **ADASYN:** Adaptive version of SMOTE
- **Pros:** Balances dataset, improves minority class recall
- **Cons:** May lead to overfitting, increases training time

**b) Undersampling (Reduce majority class)**
- **Random Undersampling:** Remove majority samples randomly
- **Tomek Links:** Removes borderline majority samples
- **NearMiss:** Keeps majority samples close to minority
- **Pros:** Faster training, reduces overfitting
- **Cons:** Loss of information, may underfit

**c) Combination**
- **SMOTE + Tomek:** Oversample then clean
- **SMOTE + ENN:** Oversample then remove noise

#### 2. Algorithm-Level Techniques

**a) Class Weights**
```python
# Scikit-learn example
model = RandomForestClassifier(class_weight='balanced')
```
- Assigns higher weight to minority class
- Forces model to pay more attention to minority
- Works with most algorithms

**b) Threshold Adjustment**
- Change decision threshold (default: 0.5)
- Lower threshold increases minority class predictions
- Use ROC curve to find optimal threshold

#### 3. Ensemble Methods

**a) Balanced Random Forest**
- Bootstrap samples are balanced
- Each tree sees balanced data

**b) EasyEnsemble**
- Creates multiple balanced subsets
- Trains ensemble on each

**c) BalancedBagging**
- Combines bagging with undersampling

#### 4. Cost-Sensitive Learning
- Assign different costs to misclassifications
- Higher cost for misclassifying minority class
- Example: False negative in cancer detection is more costly

#### 5. Anomaly Detection Approach
- Treat minority class as anomalies
- Use: Isolation Forest, One-Class SVM
- Good for extreme imbalance (1:1000+)

### Evaluation Metrics for Imbalanced Data

**Don't Use:** Accuracy (misleading!)

**Use Instead:**
1. **Precision:** TP / (TP + FP) - Quality of positive predictions
2. **Recall (Sensitivity):** TP / (TP + FN) - Coverage of actual positives
3. **F1-Score:** Harmonic mean of precision and recall
4. **F2-Score:** Weights recall higher than precision
5. **PR-AUC:** Area under Precision-Recall curve
6. **ROC-AUC:** Area under ROC curve
7. **Confusion Matrix:** See all prediction types

### Practical Strategy

**Step-by-step approach:**
1. **Measure imbalance ratio**
2. **Try class weights first** (easiest)
3. **If not sufficient, use SMOTE** (oversampling)
4. **If too much data, use undersampling**
5. **Use appropriate metrics** (F1, PR-AUC)
6. **Cross-validate** to ensure robustness
7. **Consider ensemble methods** for production

**Example Code:**
```python
from imblearn.over_sampling import SMOTE
from sklearn.metrics import classification_report

# Apply SMOTE
smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

# Train with class weights
model = RandomForestClassifier(class_weight='balanced')
model.fit(X_resampled, y_resampled)

# Evaluate properly
print(classification_report(y_test, y_pred))
```

---

## 8. Can preprocessing affect model accuracy?

**Short Answer:** Absolutely yes! Preprocessing can dramatically impact model accuracy, often by 20-50% or more.

### How Preprocessing Affects Accuracy

#### 1. **Missing Value Handling**
- **Bad Approach:** Drop all rows with missing values
  - May lose 50%+ of data
  - Introduces selection bias
- **Good Approach:** Smart imputation
  - Preserves data
  - Maintains patterns
- **Impact:** 10-30% accuracy difference

#### 2. **Feature Scaling**
- **Without Scaling:** Distance-based algorithms fail
  - Example: Feature1 (0-1000) dominates Feature2 (0-1)
  - KNN, SVM become biased
- **With Scaling:** Features contribute equally
- **Impact:** 20-40% accuracy improvement for SVM, KNN

#### 3. **Outlier Handling**
- **With Outliers:** Models learn noise
  - Linear regression slopes skewed
  - Decision boundaries distorted
- **Without Outliers:** Models learn patterns
- **Impact:** 5-15% accuracy improvement

#### 4. **Encoding Categorical Features**
- **Label Encoding for Nominal Data:**
  - Creates false relationships
  - Linear models perform poorly
- **One-Hot Encoding:**
  - Proper representation
  - Models learn correctly
- **Impact:** 15-30% accuracy difference

#### 5. **Feature Engineering**
- **Without Engineering:** Raw features only
- **With Engineering:** Meaningful combinations
  - Example: Age_Group, Fare_Per_Person
  - Captures domain knowledge
- **Impact:** 10-40% accuracy boost

### Real-World Examples

#### Example 1: Titanic Dataset (Our Project)
- **No Preprocessing:**
  - Accuracy: ~70%
  - Many missing values
  - Mixed feature scales
- **With Preprocessing:**
  - Accuracy: ~85%
  - Clean data
  - Proper encoding and scaling

#### Example 2: Credit Card Fraud Detection
- **Without Handling Imbalance:**
  - Accuracy: 99.9% (but useless!)
  - Predicts "no fraud" for everything
  - Precision for fraud: 0%
- **With SMOTE + Class Weights:**
  - Accuracy: 95%
  - F1-Score for fraud: 85%
  - Actually detects fraud!

#### Example 3: House Price Prediction
- **Without Feature Engineering:**
  - RMSE: $45,000
  - Just raw features
- **With Feature Engineering:**
  - RMSE: $25,000
  - Created: Price_per_sqft, Age_of_house, etc.
  - 44% error reduction!

### Specific Algorithm Impacts

| Algorithm | Critical Preprocessing | Accuracy Impact |
|-----------|------------------------|-----------------|
| Linear Regression | Scaling, outliers | High (30-40%) |
| Logistic Regression | Scaling, encoding | High (25-35%) |
| Decision Trees | Encoding only | Low (5-10%) |
| Random Forest | Encoding, missing values | Medium (10-20%) |
| SVM | Scaling (critical!) | Very High (40-60%) |
| KNN | Scaling, outliers | Very High (30-50%) |
| Neural Networks | Normalization, scaling | High (25-40%) |
| Naive Bayes | Encoding | Medium (15-20%) |

### Common Preprocessing Mistakes & Their Impact

1. **Not Scaling for SVM/KNN**
   - Impact: 40-60% accuracy loss
   - Fix: Always use StandardScaler

2. **Using Mean for Skewed Distributions**
   - Impact: 10-15% accuracy loss
   - Fix: Use median instead

3. **Label Encoding Nominal Features**
   - Impact: 15-25% accuracy loss
   - Fix: Use one-hot encoding

4. **Data Leakage (scaling before split)**
   - Impact: Overly optimistic results (5-10%)
   - Fix: Scale train/test separately

5. **Ignoring Class Imbalance**
   - Impact: Useless model (appears 99% accurate)
   - Fix: Use SMOTE, class weights

### Best Practices for Optimal Accuracy

1. **Understand Your Data First**
   - Explore distributions
   - Identify patterns
   - Check correlations

2. **Handle Missing Values Properly**
   - Understand why data is missing
   - Choose appropriate imputation
   - Consider creating missing indicators

3. **Scale Appropriately**
   - StandardScaler for most cases
   - MinMaxScaler for neural networks
   - RobustScaler for outliers

4. **Encode Correctly**
   - One-hot for nominal
   - Label for ordinal
   - Target encoding for high-cardinality

5. **Engineer Features**
   - Create meaningful combinations
   - Use domain knowledge
   - Test feature importance

6. **Validate Properly**
   - Use cross-validation
   - Avoid data leakage
   - Test on unseen data

7. **Iterate and Experiment**
   - Try different techniques
   - Measure impact
   - Keep what works

### Conclusion

Preprocessing is not just a preliminary step—it's often the **most important factor** in model performance. A simple model with excellent preprocessing often outperforms a complex model with poor preprocessing.

**Key Takeaway:** Spend 70-80% of your time on data preprocessing and feature engineering, and 20-30% on model selection and tuning!

---

## Summary

These questions cover fundamental concepts in data preprocessing that are essential for any machine learning project. Understanding these concepts helps build robust, accurate, and production-ready ML models.

**Remember:** 
- Quality data → Quality models
- Preprocessing is an art and science
- Always validate your preprocessing choices
- Understand your data before transforming it

---

**Author:** Surendhiran  
**Project:** AI & ML Internship - Task 1  
**Date:** December 10, 2026
