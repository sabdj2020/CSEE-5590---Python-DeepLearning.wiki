# 1. Apply K means clustering:
* dataset: https://umkc.box.com/s/a9lzu9qoqfkbhjwk5nz9m6dyybhl1wqy 
* Data Description : https://umkc.box.com/s/okcxw829g3m5efkljbtwpoft23bmvvnw 

### import libraries
```python
import pandas as pd 
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
```

### Read the data using pd.read_csv from panda library

```python
dataset = pd.read_csv('dataset/CC.csv')
print(dataset.head(5))
```
### see how many samples we have of each tenure(how many classes we have in target)
```python
print(dataset["TENURE"].value_counts())
```
## Remove any null values by the mean.

### count the null values with panda
```python
nulls = pd.DataFrame(dataset.isnull().sum().sort_values(ascending=False))
nulls.columns = ['Null Count']
nulls.index.name = 'Feature'
print(nulls)
```

### fixing null values by replacing null values by mean for MINIMUM_PAYMENTS(313 null values) and CREDIT_LIMIT (1 null value)
```python
dataset.loc[(dataset['MINIMUM_PAYMENTS'].isnull()==True),'MINIMUM_PAYMENTS']=dataset['MINIMUM_PAYMENTS'].mean()
dataset.loc[(dataset['CREDIT_LIMIT'].isnull()==True),'CREDIT_LIMIT']=dataset['CREDIT_LIMIT'].mean()
```

### count the null values with panda after replacing MINIMUM_PAYMENTS (313 null values) and CREDIT_LIMIT(1 null value)
```python
print("**************************************")
nulls = pd.DataFrame(dataset.isnull().sum().sort_values(ascending=False))
nulls.columns = ['Null Count']
nulls.index.name = 'Feature'
print(nulls)
```
### print data shape
```python
print("this is the data shape")
x = dataset.iloc[:,1:-1]
y = dataset.iloc[:-1]
print(x.shape,y.shape)
```

## Use the elbow method to find a good number of clusters with the KMeans algorithm
```python
wcss = []  #Within Cluster Sum of Squares

#elbow method to know the number of clusters
for i in range(1,10):
    kmeans = KMeans(n_clusters=i,init='k-means++',max_iter=300,n_init=10,random_state=0)
    kmeans.fit(x)
    wcss.append(kmeans.inertia_)
print(wcss)
plt.plot(range(1,10),wcss)
plt.title('the elbow method')
plt.xlabel('Number of Clusters')
plt.ylabel('Wcss')
plt.show()
```
### elbow method found that the number of clusters optimal is 3
```python
km = KMeans(n_clusters=3)
km.fit(x)
y_cluster_kmeans= km.predict(x)
from sklearn import metrics
score = metrics.silhouette_score(x, y_cluster_kmeans)
print(score)

```

***

# 2.Calculate the silhouette score for the above clustering
# 3.Try feature scaling to see if it willl improve the Silhouette score
# 4.Apply PCA on the same dataset.



