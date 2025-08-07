import pandas as pd
import matplotlib.pyplot as mt
import sklearn.linear_model as lm
from sklearn.preprocessing import LabelEncoder
mydata = pd.read_csv("big_salary_data.csv")
le= LabelEncoder()
mydata ["education_qualification_encoded" ]=le.fit_transform(mydata[ ["education_qualification"] ])
x= mydata[ ["education_qualification_encoded"] ]
y=mydata[ ["salary"] ]
print(mydata)
model= lm.LinearRegression()
model.fit(x, y)
print("coefficient:", model.coef_[0])
print("intercept:", model.intercept_[0])
print (model.predict([[0]]))
