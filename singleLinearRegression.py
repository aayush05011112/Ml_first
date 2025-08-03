#Importing the dependencies
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

data=pd.read_csv("Boston1.csv")
# print(data.head())
# print(data.info())

'''Linear regression with one feature ie.
        Independent=lstat
        Depandent=medv
'''

df_1feat=data[['lstat','medv']]
# print(df_1feat)

df_1feat.plot(kind='scatter', x='lstat', y='medv')#plot the graph in the system

#Give labels to the graph
plt.xlabel("LState value")
plt.ylabel("Median Value of house")

#show value to users
# plt.show()

#seperate the dependent and independent values

x=pd.DataFrame(df_1feat[['lstat']])
y=pd.DataFrame(df_1feat[['medv']])

#dividids the value into train and test

from sklearn.model_selection import train_test_split

x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
# print(f"X_train shape is:{x_train.shape}")
# print(f"y_train shape is:{y_train.shape}")
# print(f"X_test shape is:{x_test.shape}")
# print(f"y_train shape is:{y_test.shape}")



# create the model

from sklearn.linear_model import LinearRegression

model=LinearRegression()
# print(model)

#Fitting in the model
# y^ = m1x1+ m2x2+ m3x3...........mo , where m1....n=cofficent & mo= intercept


model.fit(x_train,y_train)
print(model.coef_)
print(model.intercept_)


#prediction of test data

y_pred=model.predict(x_test)
y_pred=pd.DataFrame(y_pred,columns=["Prediction Data"])
print(y_pred.size)
print(y_pred)




# calculating the error

from sklearn import metrics

print(f"MAE:{metrics.mean_absolute_error(y_test,y_pred)}")
print(f"MSE:{metrics.mean_squared_error(y_test,y_pred)}")
print(f"RMSE:{np.sqrt(metrics.mean_squared_error(y_test,y_pred))}")
print(f"Rsquared:{metrics.r2_score(y_test,y_pred)}")

print(f"Test of y:{y_test}")


