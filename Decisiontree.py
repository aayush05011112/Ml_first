# import pandas as pd
# import matplotlib.pyplot as plt

# data=pd.read_csv("DT.csv")
# print(data.head())

# x=pd.DataFrame(data.iloc[:,:-1])
# y=pd.DataFrame(data.iloc[:,-1])
# # print(y)

# from sklearn.tree import DecisionTreeClassifier ,plot_tree
# model=DecisionTreeClassifier()

# model.fit(x,y)


# # Plot decision tree
# plt.figure(figsize=(12,8))
# plot_tree(model, 
#           feature_names=x, 
#           class_names=y, 
#           filled=True)
# plt.show()




import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt

# 1️⃣ Load the CSV
df = pd.read_csv("/mnt/data/DT.csv")

# 2️⃣ Handle missing values
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)

# 3️⃣ Encode categorical variables
le_sex = LabelEncoder()
le_embarked = LabelEncoder()
df["Sex"] = le_sex.fit_transform(df["Sex"])
df["Embarked"] = le_embarked.fit_transform(df["Embarked"])

# 4️⃣ Select features & target
features = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
X = df[features]
y = df["Survived"]

# 5️⃣ Train Decision Tree with entropy
clf_entropy = DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=42)
clf_entropy.fit(X, y)

# 6️⃣ Show decision rules (entropy-based)
rules_entropy = export_text(clf_entropy, feature_names=features)
print(rules_entropy)

# 7️⃣ Visualize the tree (entropy, samples, classes)
plt.figure(figsize=(12,8))
plot_tree(clf_entropy, 
          feature_names=features, 
          class_names=["Died", "Survived"], 
          filled=True)
plt.show()
