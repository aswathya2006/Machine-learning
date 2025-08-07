import pandas as pd
import sklearn.linear_model as lm
mydata=pd.read_csv("weight_predict_real.csv")
x=mydata[["height","age","bmi","muscle_mass","body_fat"]]
y=mydata[["weight"]]
model=lm.LinearRegression()
model.fit(x,y)
print("coefficient:",model.coef_)
print("intercept:",model.intercept_)
getHeight=int(input("enter height in cm"))
getAge=int(input("enter age in years "))
getBmi=int(input("enter the bmi"))
getMuscleMass=int(input("enter the muscle mass in kg"))
getBodyFat=int(input("enter the body fat in percentage"))
print(model.predict([[getHeight,getAge,getBmi,getMuscleMass,getBodyFat]]))
