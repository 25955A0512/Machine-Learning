print("Hello LAX!!")
import pandas as pd
import matplotlib.pyplot as plt
df=pd.read_csv('insurance_data.csv')
df.head()
plt.scatter(df.age, df.bought_insurance, marker='+', color='r')
X=df[['age']].values
Y=df[['bought_insurance']].values
from sklearn.model_selection import train_test_split
X_train, X_test, Y_train, Y_test= train_test_split(X,Y, test_size=0.3)
from sklearn.linear_model import LogisticRegression 
model=LogisticRegression()
model.fit(X_train, Y_train)
y_pred=model.predict(X_test)
model.predict_proba(X_test)
model.score(X_test, Y_test)