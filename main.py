# -*- coding: utf-8 -*-
"""
Created on Mon Apr  6 23:17:47 2026

@author: KAUSHIK KANTHAN T
"""

# STEP 1: Import libraries
import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt

# STEP 2: Load dataset
data = pd.read_csv("data.csv")

print("Dataset:\n")
print(data)

# STEP 3: Define inputs (X) and output (y)
X = data[["Hours", "Attendance"]]
y = data["Marks"]

# STEP 4: Create and train model
model = LinearRegression()
model.fit(X, y)

print("\nModel trained successfully!")

# STEP 5: Take user input
hours = float(input("\nEnter study hours: "))
attendance = float(input("Enter attendance: "))

# STEP 6: Predict marks
prediction = model.predict([[hours, attendance]])

print("\nPredicted Marks:", round(prediction[0], 2))

# STEP 7: Plot graph (Hours vs Marks)
plt.scatter(data["Hours"], data["Marks"])
plt.xlabel("Hours Studied")
plt.ylabel("Marks")
plt.title("Study Hours vs Marks")
plt.show()