import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

data = pd.read_csv("dataset/student_data.csv")

print("Student data")
print(data)

X = data[["Hours"]]
y = data["Scores"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()

model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("\nActual scores:")
print(y_test.values)

print("\nPredicted scores:")
print(y_pred)

hours = 8

predicted_score = model.predict(pd.DataFrame({"Hours": [hours]}))

print("\nNew Student Prediction:")
print("Study Hours:", hours)
print("Predicted Score:", predicted_score[0])
