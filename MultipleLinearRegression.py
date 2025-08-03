import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data=pd.read_csv("Boston1.csv")
# print(data.head(10))


#Segerate the data

x=pd.DataFrame(data.iloc[:, :-1])
y=pd.DataFrame(data.iloc[:, -1])

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=1)

print(f"Size of X_train={x_train.shape}")
print(f"Size of X_test={x_test.shape}")
print(f"Size of y_train={y_train.shape}")
print(f"Size of y_test={y_test.shape}")

from sklearn.linear_model import LinearRegression

model=LinearRegression()
print(model)

model.fit(x_train,y_train)
print(model.coef_.flatten())
print(model.intercept_)

y_pred=model.predict(x_test)
print(y_pred)

from sklearn import metrics

print(f"Mean absolute Error={metrics.mean_absolute_error(y_test,y_pred)}")
print(f"Mean square error={metrics.mean_squared_error(y_test,y_pred)}")
print(f"Mean square error={np.sqrt(metrics.mean_squared_error(y_test,y_pred))}")
print(f"Squared error{metrics.r2_score(y_test,y_pred)}")