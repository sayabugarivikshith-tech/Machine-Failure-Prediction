import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
# now we will load the dataset
df=pd.read_csv("ai4i2020 3.csv")
print(df.head())
print(df.columns)
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df.duplicated().sum())
print(df.describe())
print(df["Machine failure"].value_counts())
df["Machine failure"].value_counts().plot(kind="bar")
plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure")
plt.ylabel("Number of Machines")
plt.show()
print(df.columns.tolist())
print(df["Type"].value_counts())
df["Type"].value_counts().plot(kind="bar")
plt.title("Distribution of Product Types")
plt.xlabel("Product Type")
plt.ylabel("Number of Products")
plt.show()
failure_by_type = df.groupby("Type")["Machine failure"].mean()
print(failure_by_type)
failure_by_type.plot(kind="bar")
plt.title("Failure Rate by Product Type")
plt.xlabel("Product Type")
plt.ylabel("Failure Rate")
plt.show()
plt.scatter(df["Air temperature [K]"], df["Process temperature [K]"])
plt.title("Air Temperature vs Process Temperature")
plt.xlabel("Air Temperature (K)")
plt.ylabel("Process Temperature (K)")
plt.show()
plt.hist(df["Rotational speed [rpm]"], bins=30)
plt.title("Distribution of Rotational Speed")
plt.xlabel("Rotational Speed (rpm)")
plt.ylabel("Frequency")
plt.show()
plt.hist(df["Rotational speed [rpm]"], bins=30)
plt.title("Distribution of Rotational Speed")
plt.xlabel("Rotational Speed (rpm)")
plt.ylabel("Frequency")
plt.show()
plt.scatter(df["Rotational speed [rpm]"], df["Torque [Nm]"])
plt.title("Torque vs Rotational Speed")
plt.xlabel("Rotational Speed (rpm)")
plt.ylabel("Torque (Nm)")
plt.show()
df["Temperature Difference"] = (
    df["Process temperature [K]"] - df["Air temperature [K]"]
)
print(df[["Air temperature [K]",
          "Process temperature [K]",
          "Temperature Difference"]].head())
df["Torque-Speed Product"] = (
    df["Torque [Nm]"] * df["Rotational speed [rpm]"]
)
print(df[["Torque [Nm]",
          "Rotational speed [rpm]",
          "Torque-Speed Product"]].head())
correlation = df.corr(numeric_only=True)
print(correlation["Machine failure"].sort_values(ascending=False))
y = df["Machine failure"]
X = df.drop(columns=[
    "Machine failure",
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
])
print("X shape:", X.shape)
print("y shape:", y.shape)
numeric_features=[
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Temperature Difference",
    "Torque-Speed Product"
]
categorical_features=["Type"]
preprocessor=ColumnTransformer([
    ("num",StandardScaler(),numeric_features),
    ("cat",OneHotEncoder(handle_unknown="ignore"),categorical_features)
])
X_train,X_test,y_train,y_test=train_test_split(
    X,y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])
model.fit(X_train, y_train)
print("Model training completed!")
y_pred = model.predict(X_test)
print(y_pred)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)