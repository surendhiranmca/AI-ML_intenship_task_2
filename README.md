# Task 2: Exploratory Data Analysis (EDA) on Titanic Dataset

## 📋 Project Overview

This project demonstrates comprehensive **Exploratory Data Analysis (EDA)** on the famous Titanic dataset as part of the AI & ML Internship program. The analysis explores passenger data to understand survival patterns, identify key features, and extract meaningful insights using statistical methods and data visualization techniques.

---

## 🎯 Objectives

- Understand data distribution using descriptive statistics
- Visualize data patterns through various charts and plots
- Identify correlations between features
- Detect outliers and anomalies
- Extract actionable insights about survival factors

---

## 🛠️ Tools & Technologies

- **Python 3.x**
- **Pandas** - Data manipulation and analysis
- **Matplotlib** - Data visualization
- **Seaborn** - Statistical data visualization
- **NumPy** - Numerical computing

---

## 📊 Dataset Information

**Dataset:** Titanic - Machine Learning from Disaster  
**Source:** [Kaggle/DataScienceDojo](https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv)

### Dataset Features:
- **PassengerId**: Unique identifier for each passenger
- **Survived**: Survival status (0 = No, 1 = Yes)
- **Pclass**: Ticket class (1 = 1st, 2 = 2nd, 3 = 3rd)
- **Name**: Passenger name
- **Sex**: Gender
- **Age**: Age in years
- **SibSp**: Number of siblings/spouses aboard
- **Parch**: Number of parents/children aboard
- **Ticket**: Ticket number
- **Fare**: Passenger fare
- **Cabin**: Cabin number
- **Embarked**: Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton)

**Dataset Size:** 891 rows × 12 columns

---

## 📁 Project Structure

```
task_2/
│
├── titanic.csv                      # Dataset file
├── eda_analysis.py                  # Main EDA script
├── README.md                        # Project documentation
│
├── missing_values.png               # Missing data visualization
├── histograms.png                   # Distribution of numerical features
├── boxplots.png                     # Outlier detection plots
├── categorical_distributions.png    # Categorical feature distributions
├── survival_analysis.png            # Survival rate by different features
├── correlation_matrix.png           # Feature correlation heatmap
└── pairplot.png                     # Pairwise feature relationships
```

---

## 🚀 How to Run

1. **Clone the repository:**
```bash
git clone https://github.com/surendhiranmca/AI-ML_intenship_task_2.git
cd AI-ML_intenship_task_2
```

2. **Install required libraries:**
```bash
pip install pandas numpy matplotlib seaborn
```

3. **Run the analysis:**
```bash
python eda_analysis.py
```

4. **View the generated visualizations** in the project directory.

---

## 🔍 Analysis Summary

### 1. Summary Statistics

**Key Statistics:**
- **Mean Age:** 29.70 years (std: 14.53)
- **Mean Fare:** $32.20 (std: $49.69)
- **Survival Rate:** 38.38% (342 out of 891 survived)
- **Gender Distribution:** 64.76% Male, 35.24% Female
- **Class Distribution:** 55.11% Third Class, 24.24% First Class, 20.65% Second Class

### 2. Missing Values Analysis

| Feature  | Missing Count | Missing % |
|----------|--------------|-----------|
| Cabin    | 687          | 77.10%    |
| Age      | 177          | 19.87%    |
| Embarked | 2            | 0.22%     |

**Insight:** Cabin information is largely missing, Age has significant missing data requiring imputation.

### 3. Key Patterns & Insights

#### 🎭 Gender Impact (Strongest Factor)
- **Female Survival Rate:** 74.20%
- **Male Survival Rate:** 18.89%
- **Conclusion:** Females were **3.93x more likely** to survive ("Women and children first" policy)

#### 💎 Passenger Class Impact
- **1st Class Survival:** 62.96%
- **2nd Class Survival:** 47.28%
- **3rd Class Survival:** 24.24%
- **Conclusion:** Higher class passengers had significantly better survival rates

#### 👶 Age Factor
- **Children (≤18):** 50.36% survival rate
- **Adults (>18):** 38.26% survival rate
- **Conclusion:** Children had higher priority in rescue efforts

#### 👨‍👩‍👧‍👦 Family Size Effect
- **Optimal Family Size:** 4 members (72.41% survival)
- **Alone or Large Families:** Lower survival rates
- **Worst Case:** Family size 8 (0% survival)
- **Conclusion:** Medium-sized families had the best survival chances

#### 💰 Economic Status (Fare)
- **High Fare (Top 25%):** 58.11% survival
- **Low Fare (Bottom 25%):** 19.73% survival
- **Conclusion:** Wealthier passengers had better access to lifeboats

#### ⚓ Port of Embarkation
- **Cherbourg (C):** 55.36% survival
- **Queenstown (Q):** 38.96% survival
- **Southampton (S):** 33.70% survival
- **Conclusion:** Port correlates with class distribution and survival

### 4. Correlation Analysis

**Strong Correlations Identified:**
- **Survived ↔ Pclass:** -0.338 (Negative - higher class → better survival)
- **Survived ↔ Fare:** 0.257 (Positive - higher fare → better survival)
- **Pclass ↔ Fare:** -0.549 (Negative - lower class number → higher fare)
- **SibSp ↔ Parch:** 0.415 (Positive - family relationships)

**Multicollinearity Check:** No significant multicollinearity detected (all |r| < 0.7)

### 5. Skewness Analysis

| Feature | Skewness | Interpretation |
|---------|----------|----------------|
| Age     | 0.389    | Fairly Symmetrical |
| Fare    | 4.787    | Highly Right-Skewed |
| SibSp   | 3.695    | Highly Right-Skewed |
| Parch   | 2.749    | Highly Right-Skewed |

### 6. Outlier Detection (IQR Method)

| Feature | Outliers | Percentage |
|---------|----------|------------|
| Age     | 11       | 1.54%      |
| Fare    | 116      | 13.02%     |
| SibSp   | 46       | 5.16%      |
| Parch   | 213      | 23.91%     |

**Notable Anomalies:**
- **Maximum Fare:** $512.33 (1st Class passenger who survived)
- **Zero Fare Passengers:** 15 (possibly crew members, 6.67% survival)
- **Age Range:** 0.42 to 80 years

---

## 📸 Visualizations

### 1. Missing Values
![Missing Values](missing_values.png)
Shows percentage of missing data for each feature with significant gaps.

### 2. Histograms - Numerical Features
![Histograms](histograms.png)
Distribution patterns showing mean and median for Age, Fare, SibSp, and Parch.

### 3. Boxplots - Outlier Detection
![Boxplots](boxplots.png)
Identifies outliers and data spread for numerical features.

### 4. Categorical Distributions
![Categorical Distributions](categorical_distributions.png)
Bar charts showing distribution of Survived, Pclass, Sex, and Embarked features.

### 5. Survival Analysis
![Survival Analysis](survival_analysis.png)
Comprehensive survival rate analysis by class, gender, port, age, and fare.

### 6. Correlation Matrix
![Correlation Matrix](correlation_matrix.png)
Heatmap showing correlations between numerical features.

### 7. Pairplot - Feature Relationships
![Pairplot](pairplot.png)
Pairwise relationships between features, colored by survival status.

---

## 💡 Key Takeaways

1. **Social Status Matters:** First-class passengers and those paying higher fares had significantly better survival rates
2. **"Women and Children First":** This maritime tradition was clearly followed during the Titanic disaster
3. **Family Dynamics:** Traveling with a small family (2-4 members) improved survival chances
4. **Data Quality Issues:** Significant missing data in Age and Cabin features
5. **Economic Inequality:** Clear disparity in survival rates based on passenger class and fare
6. **Port Effects:** Embarkation port showed correlation with survival, likely due to class distribution

---

## 📝 Interview Questions & Answers

### 1. **What is the purpose of EDA?**

**Answer:** Exploratory Data Analysis (EDA) is a critical first step in data science and machine learning that helps us:
- **Understand the structure and characteristics** of the dataset
- **Identify patterns, trends, and anomalies** in the data
- **Detect missing values and outliers** that need to be addressed
- **Discover relationships and correlations** between variables
- **Validate assumptions** about the data
- **Guide feature selection and engineering** for modeling
- **Determine appropriate preprocessing techniques** needed before model building

In essence, EDA helps us become familiar with our data before applying any machine learning algorithms, ensuring we make informed decisions throughout the data science pipeline.

---

### 2. **How do boxplots help in understanding a dataset?**

**Answer:** Boxplots (box-and-whisker plots) are powerful visualization tools that provide comprehensive information at a glance:

**What they show:**
- **Median (Q2):** The middle value (50th percentile) - shown as a line inside the box
- **Quartiles:** Q1 (25th percentile) and Q3 (75th percentile) form the box boundaries
- **Interquartile Range (IQR):** The box height represents the middle 50% of data
- **Whiskers:** Extend to 1.5 × IQR, showing the data range excluding outliers
- **Outliers:** Individual points beyond the whiskers

**Benefits:**
- **Quick outlier detection:** Points outside whiskers are potential anomalies
- **Data spread assessment:** See how dispersed or concentrated the data is
- **Skewness identification:** Asymmetric boxes indicate skewed distributions
- **Group comparisons:** Easy to compare distributions across categories
- **Data quality check:** Identify unusual values requiring investigation

In our Titanic analysis, boxplots revealed that Fare has many high-value outliers (13% of data), indicating a right-skewed distribution with some extremely expensive tickets.

---

### 3. **What is correlation and why is it useful?**

**Answer:** Correlation measures the **strength and direction of the linear relationship** between two numerical variables.

**Correlation Coefficient (r) ranges from -1 to +1:**
- **+1:** Perfect positive correlation (as one increases, the other increases)
- **0:** No linear correlation
- **-1:** Perfect negative correlation (as one increases, the other decreases)

**Interpretation Guidelines:**
- **|r| > 0.7:** Strong correlation
- **0.3 < |r| ≤ 0.7:** Moderate correlation
- **|r| ≤ 0.3:** Weak correlation

**Why correlation is useful:**
1. **Feature Selection:** Identify which features are related to the target variable
2. **Multicollinearity Detection:** Find highly correlated predictors that may cause issues in modeling
3. **Relationship Discovery:** Understand how variables interact
4. **Dimensionality Reduction:** Remove redundant features
5. **Model Interpretation:** Understand factor importance

**In our Titanic analysis:**
- **Survived ↔ Pclass:** -0.338 (negative correlation - higher class → better survival)
- **Pclass ↔ Fare:** -0.549 (moderate negative - lower class number → higher fare)
- No multicollinearity issues detected (all |r| < 0.7)

---

### 4. **How do you detect skewness in data?**

**Answer:** Skewness measures the asymmetry of a distribution. There are several methods:

**1. Visual Methods:**
- **Histograms:** Compare distribution shape to a normal curve
- **Q-Q Plots:** Plot quantiles against theoretical normal distribution
- **Boxplots:** Check if median is centered and whiskers are symmetric

**2. Statistical Measure - Skewness Coefficient:**
```
Skewness = (Mean - Mode) / Standard Deviation
```

**Interpretation:**
- **Skewness ≈ 0:** Fairly symmetrical distribution
- **0.5 < |Skewness| < 1:** Moderately skewed
- **|Skewness| > 1:** Highly skewed
- **Positive skewness:** Right-tailed (mean > median)
- **Negative skewness:** Left-tailed (mean < median)

**3. Compare Mean, Median, and Mode:**
- **Symmetric:** Mean ≈ Median ≈ Mode
- **Right-skewed:** Mode < Median < Mean
- **Left-skewed:** Mean < Median < Mode

**In our Titanic analysis:**
- **Age:** 0.389 (fairly symmetrical - normal-like distribution)
- **Fare:** 4.787 (highly right-skewed - few very expensive tickets)
- **SibSp:** 3.695 (highly right-skewed - most traveled alone)
- **Parch:** 2.749 (highly right-skewed - most had no parents/children)

**Handling skewness:** Log transformation, square root, or Box-Cox transformation can normalize skewed data for certain algorithms.

---

### 5. **What is multicollinearity?**

**Answer:** Multicollinearity occurs when **two or more independent (predictor) variables are highly correlated** with each other in a regression model.

**Why it's a problem:**
- **Unstable coefficients:** Small data changes cause large coefficient variations
- **Inflated standard errors:** Makes it hard to identify significant predictors
- **Difficulty interpreting:** Can't determine individual feature effects
- **Reduced model reliability:** Predictions may be less trustworthy
- **Overfitting risk:** Model may learn noise rather than patterns

**Detection Methods:**
1. **Correlation Matrix:** Look for |r| > 0.7-0.8 between predictors
2. **Variance Inflation Factor (VIF):** VIF > 10 indicates multicollinearity
3. **Condition Index:** Values > 30 suggest collinearity issues

**Solutions:**
- **Remove highly correlated features:** Keep one, drop others
- **Principal Component Analysis (PCA):** Create uncorrelated components
- **Regularization:** Use Ridge or Lasso regression
- **Domain knowledge:** Combine correlated features meaningfully

**In our Titanic analysis:**
- Checked all feature pairs for |r| > 0.7
- **Result:** No significant multicollinearity detected
- Highest correlation: Pclass ↔ Fare (-0.549) - moderate but acceptable
- Safe to use all features in predictive modeling

---

### 6. **What tools do you use for EDA?**

**Answer:** A comprehensive EDA toolkit includes:

**Python Libraries (Primary Focus):**
1. **Pandas:**
   - Data loading, manipulation, and cleaning
   - `describe()`, `info()`, `value_counts()`, `groupby()`
   - Handling missing values and data types

2. **Matplotlib:**
   - Basic plotting: histograms, bar charts, scatter plots
   - Customizable visualizations with fine control
   - Subplot arrangements for multiple plots

3. **Seaborn:**
   - Statistical visualizations built on Matplotlib
   - `heatmap()`, `pairplot()`, `boxplot()`, `violinplot()`
   - Beautiful default styling and color palettes

4. **NumPy:**
   - Numerical computations and statistics
   - Array operations and mathematical functions

5. **Plotly:**
   - Interactive visualizations
   - 3D plots and dashboards
   - Better for presentations and web applications

**Other Tools:**
- **Jupyter Notebooks / Google Colab:** Interactive analysis environment
- **Tableau / Power BI:** Business intelligence and dashboarding
- **Excel:** Quick preliminary analysis
- **R (ggplot2, dplyr):** Alternative to Python for statistical analysis

**In this project:** Used Pandas for data manipulation, Matplotlib and Seaborn for comprehensive visualizations including histograms, boxplots, correlation heatmaps, and pairplots.

---

### 7. **Can you explain a time when EDA helped you find a problem?**

**Answer:** In the Titanic dataset analysis, EDA revealed several critical insights:

**Problem 1: Significant Missing Data**
- **Discovery:** EDA showed 77.1% of Cabin data and 19.87% of Age data were missing
- **Impact:** Cannot use Cabin for modeling without special handling; Age requires imputation
- **Solution:** Decided to drop Cabin or use "Cabin Known" as binary feature; impute Age using median/mean or predictive methods

**Problem 2: Extreme Fare Outliers**
- **Discovery:** Boxplot analysis revealed 116 fare outliers (13% of data), with max fare $512.33
- **Impact:** Could skew model training if not handled properly
- **Solution:** Identified these as legitimate first-class tickets, not errors; consider log transformation for modeling

**Problem 3: Class Imbalance in Survival**
- **Discovery:** Only 38.38% survived (342 vs 549)
- **Impact:** Model might be biased toward predicting "not survived"
- **Solution:** Use stratified sampling, balanced class weights, or SMOTE for modeling

**Problem 4: Hidden Pattern - Gender Bias**
- **Discovery:** Female survival rate (74.2%) was 3.93x higher than male (18.9%)
- **Impact:** Gender is the strongest predictor - must be included in any model
- **Business Insight:** Validates historical "women and children first" evacuation protocol

**Problem 5: Zero Fare Passengers**
- **Discovery:** 15 passengers with $0 fare
- **Impact:** Might be data entry errors or crew members
- **Solution:** Investigate further or handle as special category

**General Lesson:** EDA prevents blindly feeding data into models. It uncovers data quality issues, identifies key patterns, and guides preprocessing decisions - ultimately leading to better model performance and interpretability.

---

### 8. **What is the role of visualization in ML?**

**Answer:** Visualization plays a crucial role throughout the entire machine learning pipeline:

**1. During EDA (Exploratory Phase):**
- **Data Understanding:** Quickly grasp distribution, patterns, and structure
- **Anomaly Detection:** Spot outliers, errors, and unusual patterns visually
- **Relationship Discovery:** Identify correlations and dependencies
- **Feature Assessment:** Evaluate feature importance and usefulness

**2. During Preprocessing:**
- **Missing Data Patterns:** Visualize where and how much data is missing
- **Transformation Validation:** Confirm normalization/scaling worked correctly
- **Feature Engineering:** Validate new features make sense

**3. During Model Building:**
- **Feature Selection:** Use correlation heatmaps to choose relevant features
- **Model Comparison:** Compare algorithm performance visually
- **Hyperparameter Tuning:** Plot learning curves and validation scores

**4. During Model Evaluation:**
- **Performance Metrics:** ROC curves, precision-recall curves, confusion matrices
- **Error Analysis:** Residual plots show where model fails
- **Learning Curves:** Detect overfitting/underfitting

**5. For Communication & Reporting:**
- **Stakeholder Presentations:** Non-technical audiences understand visuals better
- **Model Interpretation:** SHAP plots, feature importance charts
- **Business Insights:** Translate technical findings into actionable insights

**Key Visualization Types in ML:**
- **Distribution Plots:** Histograms, KDE plots, box plots
- **Relationship Plots:** Scatter plots, pair plots, correlation heatmaps
- **Categorical Analysis:** Bar charts, count plots, pie charts
- **Model Performance:** Confusion matrix, ROC curve, learning curves
- **Feature Importance:** Bar charts, SHAP plots, partial dependence plots

**In our Titanic project:**
- Histograms showed Age was fairly normal, but Fare was highly skewed
- Boxplots identified fare outliers requiring attention
- Correlation heatmap revealed Pclass and Fare relationship
- Survival analysis plots uncovered the strong gender-survival pattern
- Pairplot showed feature interactions by survival status

**Conclusion:** Visualization transforms abstract numbers into intuitive understanding, enabling better decisions at every stage of ML development. It's not just about pretty pictures - it's about insight extraction and communication.

---

## 🎓 What I Learned

Through this EDA project, I gained hands-on experience with:
- **Data Manipulation:** Loading, cleaning, and transforming data with Pandas
- **Statistical Analysis:** Computing descriptive statistics, correlations, and distributions
- **Data Visualization:** Creating informative plots with Matplotlib and Seaborn
- **Pattern Recognition:** Identifying trends, outliers, and relationships in data
- **Critical Thinking:** Interpreting results and deriving actionable insights
- **Domain Knowledge:** Understanding historical context (Titanic disaster) affects data patterns
- **Communication:** Presenting technical findings in an accessible manner

---

## 🔗 Resources & References

- [Pandas Documentation](https://pandas.pydata.org/docs/)
- [Matplotlib Documentation](https://matplotlib.org/stable/contents.html)
- [Seaborn Documentation](https://seaborn.pydata.org/)
- [Titanic Dataset - Kaggle](https://www.kaggle.com/c/titanic)
- [EDA Best Practices](https://towardsdatascience.com/exploratory-data-analysis-8fc1cb20fd15)

---

## 👨‍💻 Author

**Surendhiran**  
AI & ML Internship - Task 2  
GitHub: [@surendhiranmca](https://github.com/surendhiranmca)

---

## 📄 License

This project is part of an educational internship program and is intended for learning purposes.

---

## 🙏 Acknowledgments

- **Elevate Labs** and **Ministry of MSME, Govt of India** for the AI & ML Internship opportunity
- **DataScienceDojo** for providing the Titanic dataset
- The data science community for excellent documentation and tutorials

---

**Note:** This analysis demonstrates fundamental EDA techniques. In production scenarios, more sophisticated statistical tests, additional feature engineering, and deeper domain expertise would be applied.
