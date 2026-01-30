

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


titanic=pd.read_csv('/content/titanic.csv')

titanic.head()

titanic.shape

titanic.info()

Handlling the missing value

titanic=titanic.drop(columns='Cabin',axis=1)

titanic.info()

titanic['Age'].fillna(titanic['Age'].mean(),inplace=True)


print(titanic['Embarked'].mode()[0])

titanic['Embarked'].fillna(titanic['Embarked'].mode()[0],inplace=True)

titanic.info()

titanic.describe()

titanic.replace({'Sex':{'male':0,'female':1},'Embarked':{'S':0,'C':1,'Q':2}},inplace=True)

titanic['Survived'].value_counts()

Data Visualization

sns.set()

plt.figure(figsize=(3,3))
sns.countplot(x='Survived',data=titanic)

Aplt.figure(figsize=(3,3))
sns.countplot(x='Sex',data=titanic)

plt.figure(figsize=(3,3))
sns.countplot(x='Sex',hue='Survived',data=titanic)

plt.figure(figsize=(3,3))
sns.countplot(x='Pclass',data=titanic)

plt.figure(figsize=(5,3))
sns.countplot(x='Pclass',hue='Survived',data=titanic)

titanic.head()

model=LogisticRegression()

X=titanic.drop(columns=['PassengerId','Name','Ticket','Survived'],axis=1)
Y=titanic['Survived']

X_train,X_test,Y_train,Y_test=train_test_split(X,Y,test_size=0.2,random_state=2)

model.fit(X_train,Y_train)

print(model.score(X_train,Y_train))

print(X_train.shape,X_test.shape)

X_train_prediction=model.predict(X_train)
training_data_accuracy=accuracy_score(Y_train,X_train_prediction)

print("Accuracy Score",training_data_accuracy)

X_test_prediction=model.predict(X_test)
test_data_accuracy=accuracy_score(Y_test,X_test_prediction)

print("Accuracy Score for test data",test_data_accuracy)

def predict_survival(pclass, sex, age, sibsp, parch, fare, embarked):
    """
    sex: 0 = male, 1 = female
    embarked: 0 = S, 1 = C, 2 = Q
    """
    input_data_array = np.array([[pclass, sex, age, sibsp, parch, fare, embarked]])
    input_data = pd.DataFrame(input_data_array, columns=X_train.columns)
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        return "🟢 Passenger Survived"
    else:
        return "🔴 Passenger Did Not Survive"
result = predict_survival(
    pclass=3,
    sex=0,
    age=22,
    sibsp=1,
    parch=0,
    fare=7.25,
    embarked=0
)

print("\nPrediction Result:", result)


