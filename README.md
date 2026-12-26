# ML-TASK_1

# Machine Learning Task 1 – Sales Prediction

## 1. Project Overview
This task uses a **Linear Regression** machine learning model to predict sales from product quantity and discount.

## 2. Objective
- Load and inspect the Superstore dataset.
- Check dataset size, data types, missing values, and duplicate rows.
- Use `Quantity` and `Discount` as input features.
- Predict `Sales` using Linear Regression.
- Evaluate the model using Mean Absolute Error (MAE) and R² Score.

## 3. Technologies Used
- Python
- Pandas
- Scikit-learn
- Jupyter Notebook

## 4. Dataset
**File:** `Superstore.csv`  
**Rows:** 9,994  
**Columns:** 21

The dataset contains order, customer, location, product, sales, quantity, discount, and profit information.

> The notebook loads the CSV from `/content/Superstore.csv` (a Google Colab path). Update the path if running locally.

## 5. Code and Output

### Step 1: Import Libraries
```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
```

**Output:** Libraries imported successfully. No printed output.

### Step 2: Load Dataset
```python
df = pd.read_csv("/content/Superstore.csv", encoding='windows-1252')
```

**Output:** Dataset loaded into the DataFrame `df`. No printed output.

### Step 3: Display First Five Rows
```python
df.head()
```

**Output (preview):**
| Row ID | Order ID | Customer Name | Category | Product Name | Sales | Quantity | Discount | Profit |
|---:|---|---|---|---|---:|---:|---:|
| 1 | CA-2016-152156 | Claire Gute | Furniture | Bush Somerset Collection Bookcase | 261.9600 | 2 | 0.00 | 41.9136 |
| 2 | CA-2016-152156 | Claire Gute | Furniture | Hon Deluxe Fabric Upholstered Stacking Chairs, … | 731.9400 | 3 | 0.00 | 219.5820 |
| 3 | CA-2016-138688 | Darrin Van Huff | Office Supplies | Self-Adhesive Address Labels … | 14.6200 | 2 | 0.00 | 6.8714 |
| 4 | US-2015-108966 | Sean O'Donnell | Furniture | Bretford CR4500 Series Slim Rectangular Table | 957.5775 | 5 | 0.45 | -383.0310 |
| 5 | US-2015-108966 | Sean O'Donnell | Office Supplies | Eldon Fold 'N Roll Cart System | 22.3680 | 2 | 0.20 | 2.5164 |

Notebook display: **5 rows × 21 columns**.

### Step 4: Display Last Five Rows
```python
df.tail()
```

**Output (preview):**
| Row ID | Order ID | Customer Name | Category | Product Name | Sales | Quantity | Discount | Profit |
|---:|---|---|---|---|---:|---:|---:|
| 9990 | CA-2014-110422 | Tom Boeckenhauer | Furniture | Ultra Door Pull Handle | 25.248 | 3 | 0.20 | 4.1028 |
| 9991 | CA-2017-121258 | Dave Brooks | Furniture | Tenex B1-RE Series Chair Mats … | 91.960 | 2 | 0.00 | 15.6332 |
| 9992 | CA-2017-121258 | Dave Brooks | Technology | Aastra 57i VoIP phone | 258.576 | 2 | 0.20 | 19.3932 |
| 9993 | CA-2017-121258 | Dave Brooks | Office Supplies | It's Hot Message Books with Stickers … | 29.600 | 4 | 0.00 | 13.3200 |
| 9994 | CA-2017-119914 | Chris Cortes | Office Supplies | Acco 7-Outlet Masterpiece Power Center … | 243.160 | 2 | 0.00 | 72.9480 |

Notebook display: **5 rows × 21 columns**.

### Step 5: Check Dataset Shape
```python
df.shape
```

**Output:**
```text
(9994, 21)
```

The dataset has 9,994 records and 21 columns.

### Step 6: Check Data Types and Non-Null Counts
```python
df.info()
```

**Output:**
```text
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 9994 entries, 0 to 9993
Data columns (total 21 columns):
 #   Column         Non-Null Count  Dtype
 0   Row ID         9994 non-null   int64
 1   Order ID       9994 non-null   object
 2   Order Date     9994 non-null   object
 3   Ship Date      9994 non-null   object
 4   Ship Mode      9994 non-null   object
 5   Customer ID    9994 non-null   object
 6   Customer Name  9994 non-null   object
 7   Segment        9994 non-null   object
 8   Country        9994 non-null   object
 9   City            9994 non-null  object
 10  State           9994 non-null  object
 11  Postal Code     9994 non-null  int64
 12  Region          9994 non-null  object
 13  Product ID      9994 non-null  object
 14  Category        9994 non-null  object
 15  Sub-Category     9994 non-null object
 16  Product Name    9994 non-null  object
 17  Sales           9994 non-null  float64
 18  Quantity        9994 non-null  int64
 19  Discount        9994 non-null  float64
 20  Profit          9994 non-null  float64
dtypes: float64(3), int64(3), object(15)
memory usage: 1.6+ MB
```

### Step 7: Check Missing Values
```python
df.isnull().sum()
```

**Output:**
```text
Row ID           0
Order ID         0
Order Date       0
Ship Date        0
Ship Mode        0
Customer ID      0
Customer Name    0
Segment          0
Country          0
City             0
State            0
Postal Code      0
Region           0
Product ID       0
Category         0
Sub-Category     0
Product Name     0
Sales            0
Quantity         0
Discount         0
Profit           0
dtype: int64
```

**Result:** No missing values were found.

### Step 8: Check Duplicate Rows
```python
df.duplicated()
```

**Output preview:**
```text
0       False
1       False
2       False
3       False
4       False
        ...
9989    False
9990    False
9991    False
9992    False
9993    False
Length: 9994, dtype: bool
```

This output shows the duplicate flag for each row. The notebook displays the full Boolean Series; it does not print a duplicate count.

### Step 9: Select Features and Target
```python
X = df[['Quantity', 'Discount']]
y = df['Sales']
```

**Output:** No printed output. `X` contains the two input features (`Quantity`, `Discount`), and `y` contains the target (`Sales`).

### Step 10: Split Data into Training and Testing Sets
```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
```

**Output:**
```text
Training data: (7495, 2)
Testing data: (2499, 2)
```

### Step 11: Train the Linear Regression Model
```python
model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained successfully!")
```

**Output:**
```text
Model trained successfully!
```

### Step 12: Predict and Evaluate the Model
```python
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\\nModel Evaluation:")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)

results = pd.DataFrame({
    'Actual Sales': y_test.values,
    'Predicted Sales': y_pred
})

print("\\nActual vs Predicted Sales:")
print(results.head(10))
```

**Output:**
```text
Model Evaluation:
Mean Absolute Error: 274.0091713733989
R2 Score: 0.034867376776132164

Actual vs Predicted Sales:
   Actual Sales  Predicted Sales
0       563.808       229.683323
1        36.672       123.634841
2        37.300       147.249724
3       212.058       164.851640
4       171.288       176.659082
5        99.136       229.683323
6       340.182       153.044198
7        17.380       147.249724
8        22.620        64.597631
9        71.632       600.853012
```

## 6. Model Evaluation
- **Mean Absolute Error (MAE):** 274.0092
- **R² Score:** 0.0349

The MAE indicates that predictions differ from actual sales by about 274 sales units on average. The R² score is low, meaning `Quantity` and `Discount` alone explain only a small part of the variation in Sales. The model runs successfully, but its predictive performance is weak.

## 7. Conclusion
The Superstore dataset was loaded and inspected, with no missing values reported. A Linear Regression model was trained using Quantity and Discount to predict Sales. The model produced predictions and was evaluated using MAE and R². The low R² suggests that additional useful features and further model improvement may be needed for better sales prediction.
