import pandas as pd
import matplotlib.pyplot as plt
import sklearn.linear_model as lm
from sklearn.preprocessing import LabelEncoder
mydata=pd.read_csv("salary_data.csv")
le=LabelEncoder()
mydata["qualification_encoded"]=le.fit_transform(mydata[["qualification"]])
x=mydata[["qualification"]]
y=mydata[["salary"]]
model=lm.LinearRegression()
model.fit(x,y)
print("coefficient:",model.coef_[0])
print("intercept:",model.intercept_[0])
print(model.predict([[0]]))
