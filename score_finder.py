import pandas as pd
import matplotlib.pyplot as plt
import sklearn.linear_model as lm
mydata=pd.read_csv("study_hours_vs_scores.csv")
x=mydata[["no_of_hours"]]
y=mydata[["score"]]
plt.scatter(x,y)
plt.show()
model=lm.LinearRegression()
model.fit(x,y)
print(model.predict([[3]]))
