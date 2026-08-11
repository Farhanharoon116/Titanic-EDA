# Titanic Exploratory Data Analysis & Logistic Regression Model

This repository contains an end-to-end data analysis and machine learning project based on the classic Titanic dataset, focusing on exploratory data analysis (EDA), data cleaning, feature engineering, and predictive modeling using Logistic Regression.

## Project Overview
The primary goal of this project is to analyze passenger survival demographics, handle missing data through logical imputation, preprocess categorical features, and train a Logistic Regression model to predict passenger survival.

## Dataset
You can access the dataset used in this analysis here:
- [Titanic Training Dataset](https://www.kaggle.com/datasets/hesh97/titanicdataset-traincsv)

## Key Steps & Workflow

### 1. Exploratory Data Analysis (EDA) & Visualization
* **Survival Counts:** Visualized overall survival distribution using `seaborn` count plots.
* **Gender & Class Impact:** Examined survival rates broken down by passenger gender (`Sex`) and ticket class (`Pclass`).
* **Age Distribution:** Explored the age distribution of passengers using histograms and density plots (`distplot`)[cite: 2].
* **Socioeconomic Analysis:** Analyzed relationships between passenger class and age using box plots, revealing that wealthier passengers in higher classes tend to be older[cite: 2].

> ****

### 2. Data Cleaning & Missing Value Imputation
* **Handling Missing Ages:** Identified missing values in the `Age` column and imputed them based on the median/average age corresponding to each passenger's `Pclass` (Class 1: ~37 years, Class 2: ~29 years, Class 3: ~24 years)[cite: 2].
* **Dropping Cabin Data:** Dropped the `Cabin` column due to a high volume of missing values[cite: 2].
* **Cleaning Remaining Nulls:** Dropped any remaining rows with missing data to ensure a clean dataset for modeling[cite: 2].

> ****

### 3. Feature Engineering & Preprocessing
* Converted categorical variables (`Sex` and `Embarked`) into numerical format using pandas `get_dummies` while dropping the first column to avoid multicollinearity[cite: 2].
* Dropped unnecessary columns that do not contribute to numerical prediction, including `Name`, `Ticket`, `Sex`, and `Embarked`[cite: 2].
* Concatenated dummy variables back into the main training dataframe[cite: 2].

### 4. Model Training & Evaluation
* **Train-Test Split:** Split the preprocessed data into training and testing sets using a 70/30 split (`test_size=0.30`, `random_state=101`)[cite: 2].
* **Logistic Regression:** Trained a Logistic Regression classifier (`LogisticRegression`) on the training data[cite: 2].
* **Predictions & Accuracy:** Generated predictions on the test set and evaluated model performance using metrics such as `accuracy_score` and a comprehensive `classification_report`[cite: 2].

## Libraries Used
- **Pandas & NumPy:** Data manipulation, cleaning, and numerical operations[cite: 2].
- **Matplotlib & Seaborn:** Data visualization and plotting[cite: 2].
- **Scikit-Learn:** Model building, data splitting, Logistic Regression, and performance metrics evaluation[cite: 2].

## How to Run
1. Ensure you have Python installed along with the required libraries:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
