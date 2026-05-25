libraries needed are Pandas,skcitlearn,stats,matplotlib,numpy
we imported data of co2 emission using url file which had various explanatory variables. we developed regression plotting of each explanatory variable
with dependent variable to establish a relationship. at last we tried to predict the value of co2 in multiregression model. it is ensured the data does not violates any OLS
assumptions of multiple regression.

The following is my VS code file-
[multi regression co2 emission.ipynb](https://github.com/user-attachments/files/28226143/multi.regression.co2.emission.ipynb)

The data used file is -
https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ML0101EN-SkillsNetwork/labs/Module%202/data/FuelConsumptionCo2.csv


import pandas as pd
from sklearn import linear_model
from scipy import stats
import matplotlib.pyplot as plt
import numpy as np

df=pd.read_csv("https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-ML0101EN-SkillsNetwork/labs/Module%202/data/FuelConsumptionCo2.csv")

df.describe()
x=df[["ENGINESIZE","CYLINDERS","FUELCONSUMPTION_CITY","FUELCONSUMPTION_HWY","FUELCONSUMPTION_COMB","FUELCONSUMPTION_COMB_MPG"]]
y=df[["CO2EMISSIONS"]]
regr=linear_model.LinearRegression()
regr.fit(x,y)
#giving our coefficinet and intercepts
print(regr.coef_)
print(regr.intercept_)
#now plotting our data with fuel consumption and co2 emission
plt.scatter(df.FUELCONSUMPTION_COMB,df.CO2EMISSIONS,color="blue")
plt.xlabel("FUELCONSUMPTION_COMB")
plt.ylabel("CO2EMISSIONS")
plt.show()
#correaltion between fuel consumption and co2 emission
print("correlation between fuel consumption and co2 emission is ",stats.pearsonr(df.FUELCONSUMPTION_COMB,df.CO2EMISSIONS))
#plotting engine size and co2 emmissiom
plt.scatter(df.ENGINESIZE,df.CO2EMISSIONS,color="red")
plt.xlabel("ENGINESIZE")
plt.ylabel("CO2EMISSIONS")
plt.show()
print("correlation between engine size and co2 emission is ", stats.pearsonr(df.ENGINESIZE,df.CO2EMISSIONS))
#plotting cylinder and co2 emmission
plt.scatter(df.CYLINDERS,df.CO2EMISSIONS,color="green")
plt.xlabel("CYLINDERS")
plt.ylabel("CO2EMISSIONS")
plt.show()
print("correlation between cylinder and co2 emission is ", stats.pearsonr(df.CYLINDERS,df.CO2EMISSIONS))

y_predict = df.ENGINESIZE*regr.coef_[0][0] + df.CYLINDERS*regr.coef_[0][1] + df.FUELCONSUMPTION_CITY*regr.coef_[0][2] + df.FUELCONSUMPTION_HWY*regr.coef_[0][3] + df.FUELCONSUMPTION_COMB*regr.coef_[0][4] + regr.intercept_[0]
print("predicted co2 emission is ", y_predict)

<img width="710" height="458" alt="image" src="https://github.com/user-attachments/assets/32683561-7a4a-41f6-be8e-c38bb6485bfb" />
<img width="713" height="470" alt="image" src="https://github.com/user-attachments/assets/80a97d0f-83da-44a6-9aa8-354e7f2457ff" />

<img width="729" height="488" alt="image" src="https://github.com/user-attachments/assets/bef3badd-ca9a-479a-bd28-97169020abad" />
<img width="701" height="482" alt="image" src="https://github.com/user-attachments/assets/36f2ce8b-ac1c-4372-97d2-b2d2e1a8e29f" />
<img width="722" height="493" alt="image" src="https://github.com/user-attachments/assets/2e590853-7842-49e5-aa39-795f96aa0522" />
<img width="706" height="474" alt="image" src="https://github.com/user-attachments/assets/f6cd4545-9e69-4ebd-98ed-768b0beeef72" />


