import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, classification_report , roc_auc_score , roc_curve

# Load Data
data = pd.read_csv("heart1.csv")
print(data["target"].value_counts())
sns.countplot(x="target", hue="target", data=data, palette="hls", legend=False)
plt.show()

# Features & Target
x = data.iloc[:, :-1]
y = data.iloc[:, -1]  # 1D array instead of DataFrame

# Split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=1)

# Scale Data
scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# Logistic Regression
logmodel = LogisticRegression(max_iter=1000)
logmodel.fit(x_train, y_train)

# Predictions
y_pred = logmodel.predict(x_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
print(cm)
ConfusionMatrixDisplay(cm).plot()
plt.show()

# Classification Report
print(classification_report(y_test, y_pred))

#Probality
proba=logmodel.predict_proba(x_test)

#ROC
fpr,tpr,tresshold=roc_curve(y_test,proba[:,1])

#ploting
plt.figure()
plt.plot(fpr,tpr)
plt.plot([0, 1], [0, 1], 'r--', label="Random Model") 
plt.xlabel("False Positive Rate")
plt.ylabel("True Postive Rate")
plt.title("ROC")
plt.show()

print(roc_auc_score(y_test,y_pred))
