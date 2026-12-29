
# 1. Importing Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# 2. Loading Dataset
df = pd.read_csv("Boston.csv")

# 3. Data Preprocessing
df = df.drop(columns=['Unnamed: 0'], errors='ignore')
X = df.drop('medv', axis=1)
y = df['medv']

# 4. Train and Test Splitting
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# 5. Model Training
model = LinearRegression()
model.fit(X_train, y_train)

# 6. Testing and Evaluation
y_pred = model.predict(X_test)

print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# 7. Prediction
new_house = pd.DataFrame([{
    'crim': 0.05,
    'zn': 0,
    'indus': 5,
    'chas': 0,
    'nox': 0.5,
    'rm': 6.5,
    'age': 60,
    'dis': 4,
    'rad': 4,
    'tax': 300,
    'ptratio': 18,
    'black': 390,
    'lstat': 10
}])

prediction = model.predict(new_house)
print("Predicted House Price:", prediction[0])
