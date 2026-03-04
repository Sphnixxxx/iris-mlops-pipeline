#import libraries
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


#loading the dataset from csv file 

import pandas as pd
import os

# Loading the dataset from a CSV file
def load_data(file_path):
    print(f"Loading data from: {file_path}")
    try:
        df = pd.read_csv(file_path)
        return df
    except FileNotFoundError:
        print(f"File not found: {file_path}")
        return None

# Print current working directory for debugging
print(f"Current Working Directory: {os.getcwd()}")

# Ensure the file path is correct (adjust it if necessary)
df = load_data("./data/iris.csv")
if df is not None:
    print("Data loaded successfully!")
else:
    print("Failed to load data.")
    

#splitting the dataset into features and target variable
X = df.drop('target',axis=1)
y = df['target']


#splitting the dataset into training and testing sets
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,stratify=y,random_state=42) 

#training the logistic regression model
model = LogisticRegression(max_iter=200)
model.fit(X_train,y_train)

#making predictions on the test set
y_pred = model.predict(X_test)

#evaluating the model
accuracy = accuracy_score(y_test,y_pred)
report = classification_report(y_test,y_pred)
conf_matrix = confusion_matrix(y_test,y_pred)

print(f"\nAccuracy: {accuracy}")
print("Classification Report:")
print(report)

#visualizing the confusion matrix
import seaborn as sns
import matplotlib.pyplot as plt
sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()

