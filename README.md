# Data Cleaning & Preprocessing - Titanic Dataset

## AI & ML Internship - Task 1

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-Latest-green.svg)](https://pandas.pydata.org/)
[![scikit--learn](https://img.shields.io/badge/scikit--learn-Latest-orange.svg)](https://scikit-learn.org/)

## 📋 Project Overview

This project demonstrates comprehensive data cleaning and preprocessing techniques on the Titanic dataset. It covers all essential steps required to prepare raw data for machine learning models, including handling missing values, encoding categorical features, scaling numerical features, and detecting/removing outliers.

## 🎯 Objective

Learn how to clean and prepare raw data for Machine Learning by implementing industry-standard preprocessing techniques.

## 🛠️ Tools & Technologies

- **Python 3.8+**
- **Pandas** - Data manipulation and analysis
- **NumPy** - Numerical computing
- **Matplotlib** - Data visualization
- **Seaborn** - Statistical data visualization
- **Scikit-learn** - Machine learning preprocessing tools

## 📁 Project Structure

```
.
├── data/
│   ├── titanic.csv              # Original Titanic dataset
│   └── titanic_cleaned.csv      # Cleaned and preprocessed dataset
├── visualizations/
│   ├── missing_values.png       # Missing values visualization
│   ├── feature_scaling.png      # Before/after scaling comparison
│   ├── outliers_boxplot.png     # Outlier detection boxplots
│   ├── outliers_after_removal.png  # Boxplots after outlier removal
│   └── correlation_heatmap.png  # Feature correlation matrix
├── notebooks/
│   └── Data_Cleaning_Preprocessing.ipynb  # Jupyter notebook with detailed explanations
├── data_preprocessing.py        # Main Python script
├── requirements.txt             # Python dependencies
├── interview_answers.md         # Answers to interview questions
└── README.md                    # Project documentation
```

## 🚀 Getting Started

### Prerequisites

Make sure you have Python 3.8 or higher installed on your system.

### Installation

1. Clone this repository:
```bash
git clone https://github.com/surendhiranmca/AI-ML_intenship_task_10122026.git
cd AI-ML_intenship_task_10122026
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

### Running the Project

#### Option 1: Run the Python Script
```bash
python data_preprocessing.py
```

This will:
- Load the Titanic dataset
- Perform all preprocessing steps
- Generate visualizations in the `visualizations/` folder
- Save the cleaned dataset to `data/titanic_cleaned.csv`

#### Option 2: Use the Jupyter Notebook
```bash
jupyter notebook notebooks/Data_Cleaning_Preprocessing.ipynb
```

The notebook provides an interactive experience with detailed explanations for each step.

## 📊 Data Preprocessing Steps

### 1. Data Exploration
- Load the dataset and display basic information
- Check data types and shape
- Identify missing values
- Generate statistical summaries

**Key Findings:**
- Total records: 891
- Features: 12
- Missing values found in: Age (19.87%), Cabin (77.10%), Embarked (0.22%)

### 2. Handle Missing Values

| Column | Strategy | Reason |
|--------|----------|--------|
| Age | Median Imputation | Numerical feature, not normally distributed |
| Embarked | Mode Imputation | Categorical feature with minimal missing data |
| Cabin | Drop Column | Too many missing values (>77%) |
| Fare | Median Imputation | Numerical feature (if missing) |

**Result:** Zero missing values after imputation

### 3. Encode Categorical Features

#### Label Encoding
- **Sex**: Converted to binary (Female=0, Male=1)
- **Title**: Extracted from Name and encoded

#### One-Hot Encoding
- **Embarked**: Created dummy variables (Embarked_Q, Embarked_S)

#### Feature Engineering
- Extracted **Title** from passenger names (Mr, Mrs, Miss, Master, Rare)
- Grouped rare titles into a single category

### 4. Feature Scaling (Standardization)

Applied **StandardScaler** to numerical features:
- Age
- Fare
- SibSp (Siblings/Spouses)
- Parch (Parents/Children)

**Formula:** `z = (x - μ) / σ`

**Result:** Features transformed to have mean=0 and std=1

### 5. Outlier Detection & Removal

**Method:** Interquartile Range (IQR)
- Lower Bound = Q1 - 1.5 × IQR
- Upper Bound = Q3 + 1.5 × IQR

**Outliers Detected:**
- Age: 66 outliers (7.41%)
- Fare: 116 outliers (13.02%)
- SibSp: 46 outliers (5.16%)
- Parch: 213 outliers (23.91%)

**Result:** Dataset reduced from 891 to 577 rows after outlier removal

## 📈 Visualizations

All visualizations are automatically generated and saved in the `visualizations/` folder:

1. **Missing Values Bar Chart** - Shows count of missing values per column
2. **Feature Scaling Comparison** - Histograms before and after standardization
3. **Outlier Detection Boxplots** - Identifies outliers in numerical features
4. **Boxplots After Removal** - Clean data distributions
5. **Correlation Heatmap** - Shows relationships between features

## 📊 Final Dataset Statistics

- **Original Dataset:** 891 rows × 12 columns
- **Final Dataset:** 577 rows × 13 columns
- **Missing Values:** 0
- **Encoded Features:** Sex_Encoded, Title_Encoded, Embarked_Q, Embarked_S
- **Scaled Features:** Age, Fare, SibSp, Parch

## 🎓 Key Learnings

### Data Cleaning
- **Missing data types:** MCAR (Missing Completely at Random), MAR (Missing at Random), MNAR (Missing Not at Random)
- **Imputation strategies:** Mean, median, mode, forward/backward fill, KNN imputation
- **When to drop:** High missing percentage (>70%), non-essential features

### Encoding Techniques
- **Label Encoding:** For binary/ordinal features
- **One-Hot Encoding:** For nominal features with multiple categories
- **Target Encoding:** For high-cardinality features (not used here)

### Feature Scaling
- **Normalization:** Scales to [0, 1] range → `(x - min) / (max - min)`
- **Standardization:** Scales to mean=0, std=1 → `(x - μ) / σ`
- **When to use:** Required for distance-based algorithms (KNN, SVM, Neural Networks)

### Outlier Detection
- **Statistical methods:** Z-score, IQR, Modified Z-score
- **Visualization methods:** Boxplots, scatter plots
- **Treatment:** Remove, cap (winsorization), transform

## 🔍 Why Preprocessing Matters

1. **Improves Model Accuracy** - Clean data leads to better predictions
2. **Prevents Bias** - Proper handling of missing data prevents skewed results
3. **Enables Algorithm Performance** - Scaling ensures algorithms converge faster
4. **Feature Compatibility** - Encoding makes categorical data usable
5. **Reduces Overfitting** - Outlier removal prevents model from learning noise

## 📝 Interview Questions Covered

Detailed answers to the following questions are available in `interview_answers.md`:

1. What are the different types of missing data?
2. How do you handle categorical variables?
3. What is the difference between normalization and standardization?
4. How do you detect outliers?
5. Why is preprocessing important in ML?
6. What is one-hot encoding vs label encoding?
7. How do you handle data imbalance?
8. Can preprocessing affect model accuracy?

## 🤝 Contributing

This is an educational project for the AI & ML Internship. Feel free to fork and experiment!

## 📄 License

This project is for educational purposes as part of the AI & ML Internship program.

## 👤 Author

**Surendhiran**
- GitHub: [@surendhiranmca](https://github.com/surendhiranmca)

## 🙏 Acknowledgments

- Dataset source: [Kaggle Titanic Dataset](https://www.kaggle.com/c/titanic)
- AI & ML Internship Program by Elevate Labs

---

**Note:** This project demonstrates fundamental data preprocessing skills essential for any machine learning pipeline. The techniques learned here are applicable to various real-world datasets and ML problems.
