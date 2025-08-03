import pandas as pd
import numpy as np
# from sklearn.model_selection import train_test_split

data=pd.read_csv("heart1.csv")
# print(data.head(10))
print(data.describe())
print(data.info()) 


# x=pd.DataFrame(data.iloc[:,:-1])
# y=pd.DataFrame(data.iloc[:,-1])
# # print(x.shape)

# x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)

# from sklearn.linear_model import LinearRegression

# model=LinearRegression()

# model.fit(x_train,y_train)
# print(f"Coeffient:{model.coef_}")
# print(f"Intercept:{model.intercept_}")

# y_predict=model.predict(x_test)
# y_predict=pd.DataFrame(y_predict,columns=["Prediction"])

# from sklearn import metrics

# print(f"MAE:{metrics.mean_absolute_error(y_test,y_predict)}")
# print(f"MSE:{metrics.mean_squared_error(y_test,y_predict)}")
# print(f"RMSE:{np.sqrt(metrics.mean_squared_error(y_test,y_predict))}")
# print(f"Rsquared:{metrics.r2_score(y_test,y_predict)}")
