import pandas as pd
import matplotlib.pyplot as plt
import sklearn.linear_model as lm
mydata=pd.read_csv("data_height.csv")
x=mydata[["height"]]
y=mydata[["weight"]]
plt.scatter(x,y)
plt.show()
model=lm.LinearRegression()
model.fit(x,y)
print(model.predict([[160]]))