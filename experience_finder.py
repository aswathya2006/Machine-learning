import pandas as pd
import matplotlib.pyplot as plt
import sklearn.linear_model as lm
mydata=pd.read_csv("age_experience.csv")
x=mydata[["age"]]
y=mydata[["experience"]]
plt.scatter(x,y)
plt.show()
model=lm.LinearRegression()
model.fit(x,y)
print(model.predict([[25]]))
