# 1. Apply K means clustering:
* dataset: https://umkc.box.com/s/a9lzu9qoqfkbhjwk5nz9m6dyybhl1wqy 
* Data Description : https://umkc.box.com/s/okcxw829g3m5efkljbtwpoft23bmvvnw 

### import libraries
```python
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.cluster import KMeans
from sklearn import metrics
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
```

### Read the data using pd.read_csv from panda library

```python
dataset = pd.read_csv('dataset/CC.csv')
print(dataset.head(5))
```
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP6/Documentation/out0-head.JPG)
### see how many samples we have of each tenure(how many classes we have in target)
```python
print(dataset["TENURE"].value_counts())
```

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP6/Documentation/out1.JPG)
## Remove any null values by the mean.

### count the null values with panda
```python
nulls = pd.DataFrame(dataset.isnull().sum().sort_values(ascending=False))
nulls.columns = ['Null Count']
nulls.index.name = 'Feature'
print(nulls)
```

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP6/Documentation/out2-nullvalues.JPG)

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
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP6/Documentation/out3-nullreplaced.JPG)

### print data shape
```python
print("this is the data shape")
x = dataset.iloc[:,1:-1]
y = dataset.iloc[:-1]
print(x.shape,y.shape)
```
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP6/Documentation/out4-shape.JPG)

## Use the elbow method to find a good number of clusters with the KMeans algorithm
```python
wcss = []  #Within Cluster Sum of Squares

#elbow method to know the number of clusters
for i in range(1,10):
    kmeans = KMeans(n_clusters=i,init='k-means++',max_iter=300,n_init=10,random_state=0)
    kmeans.fit(x)
    wcss.append(kmeans.inertia_)
print(wcss)

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP6/Documentation/out5-wcss.JPG)
plt.plot(range(1,10),wcss)
plt.title('the elbow method')
plt.xlabel('Number of Clusters')
plt.ylabel('Wcss')
plt.show()
```
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP6/Documentation/out6-cluster.JPG)
### elbow method found that the number of clusters optimal is 3
```python
km = KMeans(n_clusters=3)
km.fit(x)
y_cluster_kmeans= km.predict(x)

```

***

# 2.Calculate the silhouette score for the above clustering
using ```python from sklearn import metrics ```
```python
score = metrics.silhouette_score(x, y_cluster_kmeans)
print(score)

```
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP6/Documentation/out7-sil-before.JPG)
***
# 3.Try feature scaling to see if it willl improve the Silhouette score

```python
scaler = StandardScaler()
scaler.fit(x)
x_scaler = scaler.transform(x)

km = KMeans(n_clusters=3)
km.fit(x_scaler)
y_cluster_kmeans = km.predict(x_scaler)
score = metrics.silhouette_score(x_scaler, y_cluster_kmeans)
print("silhouette score after scaler")
print(score)

```

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP6/Documentation/out-score-before-scaling.JPG)
***
# 4.Apply PCA on the same dataset.

```python
pca = PCA(3)
x_pca = pca.fit_transform(x_scaler)
df = pd.DataFrame(data=x_pca)
fdf = pd.concat([df,dataset[['TENURE']]],axis=1)
print(fdf)

```
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP6/Documentation/out8-pca.JPG)

## BONUS POINTS
### Apply kmeans algorithm on the PCA result and report your observation if the score improved or not?

```python
print("silhouette score after scaler and PCA")
km = KMeans(n_clusters=3)
km.fit(x_pca)
y_cluster_kmeans = km.predict(x_pca)
score = metrics.silhouette_score(x_pca, y_cluster_kmeans)
print(score)
```

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP6/Documentation/kmean%2Bpca-score.JPG)

The score is improved from 0.26728393528907846 to 0.3820903692286105 with PCA + KMEAN