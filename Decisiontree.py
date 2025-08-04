import pandas as pd
import matplotlib.pyplot as plt

data=pd.read_csv("heart1.csv")
print(data.head())

x=pd.DataFrame(data.iloc[:,:-1])
y=pd.DataFrame(data.iloc[:,-1])
# print(y)

from sklearn.tree import DecisionTreeClassifier ,plot_tree
model=DecisionTreeClassifier()

model.fit(x,y)


# Plot decision tree
plt.figure(figsize=(12,8))
plot_tree(model, 
          feature_names=x, 
          class_names=y, 
          filled=True)
plt.show()

