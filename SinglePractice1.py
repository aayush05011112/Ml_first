import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics


data=pd.read_csv("Boston1.csv")
# print(data.head(10))

data1=data[["age","medv"]]
# print(data1.head(10))

data1.plot(kind="scatter",x="age",y="medv")
plt.xlabel("Age of the house")
plt.ylabel("Medium value of house per 1000%")
plt.title("Age VS Price")
# plt.show()

x=pd.DataFrame(data.iloc[:,:-1])
y=pd.DataFrame(data.iloc[:,-1])

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

print(f"Size of x_train:{x_train.shape}")
print(f"Size of y_train:{y_train.shape}")
print(f"Size of x_test:{x_test.shape}")
print(f"Size of y_test:{y_test.shape}")


model=LinearRegression()
model.fit(x_train,y_train)

print(f"Coefficent of linear regression:{model.coef_}")
print(f"Intercept of linear regression:{model.intercept_}")

y_predict=model.predict(x_test)
y_predict=pd.DataFrame(y_predict,columns=["Prediction"])
print(y_predict)


print(f"MAE:{metrics.mean_absolute_error(y_test,y_predict)}")
print(f"MSE:{metrics.mean_squared_error(y_test,y_predict)}")
print(f"RMSE:{np.sqrt(metrics.mean_squared_error(y_test,y_predict))}")
print(f"Squared Error:{metrics.r2_score(y_test,y_predict)}")
