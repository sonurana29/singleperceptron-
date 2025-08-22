import pandas as pd
import matplotlib.pyplot as plt #for Graph
import seaborn as sns 
from mlxtend.plotting import plot_decision_regions 
from sklearn.model_selection import train_test_split #used for split data for training & testing
from sklearn.linear_model import Perceptron

dataset = pd.read_csv("E:\DeepLearning\demo.csv")
#print(dataset.head())
plt.figure(figsize=(4,3))
sns.scatterplot(x="Hours_Studied",y="Sleep_Hours", data=dataset,hue="Pass")
#plt.show()
x = dataset.iloc[:,:-1] #All Rows & all columns except last column (Pass column)
y=dataset["Pass"]
#print(x)
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.20, random_state=10)

pr= Perceptron()
pr.fit(x_train,y_train)  #model is ready

#check model is overfitting
# print(pr.score(x_train,y_train)*100)
# print(pr.score(x_test,y_test)*100)
plot_decision_regions(x.to_numpy(),y.to_numpy(), clf=pr)
plt.show()



