import pandas as pd
import matplotlib.pyplot as plt
import sklearn.linear_model as lm
mydata=pd.read_csv("age_sleep.csv")
x=mydata[["age"]]
y=mydata[["sleep"]]
plt.scatter(x,y)
plt.show()
model=lm.LinearRegression()
model.fit(x,y)
print(model.predict([[20]]))

