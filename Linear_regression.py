print("hello lax")
#importing libraries
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

#Loading data
data=pd.read_csv('homeprices.csv')

#creating features and labels
X=data['area'].values
Y=data['price'].values
X=X.reshape(-1,1)

#splitting data into training and testing data
x_train, x_test, y_train, y_test=train_test_split(X,Y, test_size=0.30)

#training the model
lr=LinearRegression()
lr.fit(x_train, y_train)
y_pred=lr.predict(x_test)

#visualization
plt.scatter(X,Y,color='black',label='Actual points')
plt.plot(x_test, y_pred, color='r',label='predicted points')
plt.xlabel('area')
plt.ylabel('price')
plt.legend()
plt.grid(True,alpha=0.5)

#calculating r2 score
r2=r2_score(y_test,y_pred)

#predicting price for area 5000
lr.predict([[5000]])