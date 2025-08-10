import seaborn
import pandas as pd
import numpy
import sklearn
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

dataset = pd.read_csv("iris.csv")
'''
print(dataset.head(5))
print(dataset.shape)
print(dataset.describe())
'''

dataset = dataset.drop('Id', axis=1)
'''
print(dataset.head(5))
print(dataset.describe())

dataset.hist()
plt.show()
'''

arry = dataset.values
X = arry[:, 0:4] # [Rows, Columns] อ่านทุกแถว, อ่านตั้งแต่คอลัมน์ที่ 0 และนับไปอีก 4 คอลัมน์
Y = arry[:, 4] # [Rows, Columns] อ่านทุกแถว, อ่านตั้งแต่คอลัมน์ที่ 4/ อ่านคอลัมน์ที่ 4 เท่านั้น

test_size=0.20
seed = 7

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=test_size, random_state=seed)

svn = SVC()
svn.fit(X_train, Y_train)

X_new = numpy.array([[4.7, 3, 1.3, 0.2], [6.2, 2.8, 4.1, 1.4]])
prediction = svn.predict(X_new)
print("Prediction: {}".format(prediction))