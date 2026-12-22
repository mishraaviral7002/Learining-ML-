import numpy as np
import pandas as pd
from sklearn import neighbors , metrics
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder



data = pd.read_csv('car.data')
# print(data.head())


X = data[['buying','maint','doors','persons','lug_boot','safety']].values

y = data[['class']]


#Conversion Of Data


Le = LabelEncoder()
for i in range(len(X[0])):
    X[: ,i] = Le.fit_transform(X[: ,i])

x = pd.DataFrame(X)
# print(x.head())


#y n

label_mapping = {
    'unacc' :0,
    'acc':1,
    'good':2,
    'vgood':3
}


y['class'] =y['class'].map(label_mapping)

y =np.array(y)
print(y)




knn = neighbors.KNeighborsClassifier(n_neighbors=15 ,weights='uniform')

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)
knn.fit(X_train,y_train)

predictions = knn.predict(X_test)

accuracy  = metrics.accuracy_score(y_test,predictions)
print(accuracy)
