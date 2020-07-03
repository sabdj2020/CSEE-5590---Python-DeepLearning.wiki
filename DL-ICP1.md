Source Code:
https://umkc.box.com/s/3cvfiwc81lhgygc67deyeqs8m858lld0

**task1:** Add more Dense layers to the existing code and check how the accuracy changes.(Use the use case)

**task2:** Change the data source to Breast Cancer dataset * available in the source and make required changes

**task3:** Normalize the data before feeding the data to the model and check how the normalization change your accuracy (code given below).<br>
```python
from sklearn.preprocessing import StandardScaler
   sc = StandardScaler()

```

## task1: Add more Dense layers to the existing code and check how the accuracy changes.(Use the use case)

```python
my_first_nn.add(Dense(40, input_dim=8, activation='relu'))
my_first_nn.add(Dense(40, input_dim=40, activation='relu'))
my_first_nn.add(Dense(40, input_dim=8, activation='relu'))

```

```python
# load dataset
from sklearn.model_selection import train_test_split
import pandas as pd
import numpy as np
import pandas
from keras.models import Sequential
from keras.layers.core import Dense, Activation

data = pd.read_csv("data/diabetes.csv", header=None).values

X_train, X_test, Y_train, Y_test = train_test_split(data[:,0:8], data[:,8],
                                                    test_size=0.25, random_state=87)
np.random.seed(155)
my_first_nn = Sequential() # create model

# add relu dense layer
my_first_nn.add(Dense(40, input_dim=8, activation='relu'))
my_first_nn.add(Dense(40, input_dim=40, activation='relu'))
my_first_nn.add(Dense(40, input_dim=8, activation='relu'))

my_first_nn.add(Dense(1, activation='sigmoid')) # output layer
my_first_nn.compile(loss='binary_crossentropy', optimizer='adam', metrics=['acc'])
my_first_nn_fitted = my_first_nn.fit(X_train, Y_train, epochs=100,
                                     initial_epoch=0)
print(my_first_nn.summary())
print(my_first_nn.evaluate(X_test, Y_test))


```
### output after adding dense layers to the code source
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP1/Documentation/screen/output1.JPG)

## task2: Change the data source to Breast Cancer dataset * available in the source and make required changes

```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers.core import Dense
from sklearn.preprocessing import LabelEncoder
# read the data set
data = pd.read_csv('data/breastcancer.csv')

# Select rows with particular indices and particular columns
x = data.iloc[:, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31]]
# LabelEncoder() used to normalize labels.
label = LabelEncoder()
# Fit label encoder and return encoded labels with diagnosis
data['d'] = label.fit_transform(data['diagnosis'].astype('str'))
y = data['d']

X_train, X_test, Y_train, Y_test = train_test_split(x, y, test_size=0.25, random_state=87)
np.random.seed(155)

my_first_nn = Sequential()                                   # create model
my_first_nn.add(Dense(40, input_dim=29, activation='relu'))  # hidden layer
my_first_nn.add(Dense(1, activation='sigmoid'))              # output layer
my_first_nn.compile(loss='binary_crossentropy', optimizer='adam', metrics=["accuracy"])
my_first_nn_fitted = my_first_nn.fit(X_train, Y_train, epochs=100, verbose=0, initial_epoch=0)

print(my_first_nn.summary())
print(my_first_nn.evaluate(X_test, Y_test, verbose=0))

```
### output after changing the source code to breastcancer.csv dataset
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP1/Documentation/screen/output2.JPG)
## task3: Normalize the data before feeding the data to the model and check how the normalization change your accuracy (code given below).
```python
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from keras.models import Sequential
from keras.layers.core import Dense
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler

data = pd.read_csv('data/breastcancer.csv')
# Select rows with particular indices and particular columns
x = data.iloc[:, [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 31]]
# LabelEncoder() used to normalize labels.
label = LabelEncoder()
# Fit label encoder and return encoded labels with diagnosis
data['d'] = label.fit_transform(data['diagnosis'].astype('str'))
y = data['d']

X_train, X_test, Y_train, Y_test = train_test_split(x, y, test_size=0.25, random_state=87)
# scale the data
scale = StandardScaler()
X_train = scale.fit_transform(X_train)
X_test = scale.transform(X_test)

np.random.seed(155)
my_first_nn = Sequential()                                   # create a sequential model
my_first_nn.add(Dense(30, input_dim=29, activation='relu'))  # hidden layer
my_first_nn.add(Dense(1, activation='sigmoid'))              # output layer
my_first_nn.compile(loss='binary_crossentropy', optimizer='adam', metrics=["accuracy"])
my_first_nn_fitted = my_first_nn.fit(X_train, Y_train, epochs=100, verbose=0, initial_epoch=0)

print(my_first_nn.summary())
print(my_first_nn.evaluate(X_test, Y_test, verbose=0))

```
### output after scaling and fitting the model with scaled datas
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP1/Documentation/screen/output3.JPG)

