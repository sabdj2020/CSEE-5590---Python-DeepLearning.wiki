### QUESTIONS:
* Save the model and use the saved model to predict on new text data (ex, “A lot of good things are happening. We are respected again throughout the world, and that's a great thing.@realDonaldTrump”)
* Apply GridSearchCV on the source code provided in the class
* Apply the code on spam data set available in the source code (text classification on the spam.csv data set)

Source Code:
https://umkc.box.com/s/xrxrv8un2xen18yb1p9nq2xw70tm849g 

### Question1: Save the model and use the saved model to predict on new text data (ex, “A lot of good things are happening. We are respected again throughout the world, and that's a great thing.@realDonaldTrump”)


```python
# save the model and load it
model.save('model.h5')
mod = load_model('model.h5')
print(mod.summary())
```
```python
# use the saved model to predict on new text data 
txt = [['A lot of good things are happening. We are respected again throughout the world, and thats a great '
         'thing.@realDonaldTrump']]
max_data = pd.DataFrame(txt, index=range(0, 1, 1), columns=list('t'))
max_data['t'] = max_df['t'].apply(lambda x: x.lower())
max_data['t'] = max_df['t'].apply((lambda x: re.sub('[^a-zA-z0-9\s]', '', x)))
features = 2000
tokenizer = Tokenizer(num_words=features, split=' ')
tokenizer.fit_on_texts(max_data['t'].values)
X = tokenizer.texts_to_sequences(max_data['t'].values)
X = pad_sequences(X, maxlen=28)
out = mod.predict(X)
print(out)
print(numpy.where(max(out[0])), ":", (max(out[0])))
print(numpy.argmax(out))
print(mod.summary())
```
[question1-entire code source](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP5/question1.ipynb)

### OUTPUT

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP5/documentation/out1.JPG)


### Question2: Apply GridSearchCV on the source code provided in the class

```python
print(X_train.shape,Y_train.shape)
print(X_test.shape,Y_test.shape)
model = KerasClassifier(build_fn=createmodel,verbose=0)
epochs = [1, 2]
param_grid= dict(epochs=epochs)
grid  = GridSearchCV(estimator=model, param_grid=param_grid, n_jobs=1)
grid_result= grid.fit(X_train, Y_train,batch_size=32)
print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
```

[question2-complete source code](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP5/question2.ipynb)

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP5/documentation/out2.JPG)
### Question3: Apply the code on spam data set available in the source code (text classification on the spam.csv data set)

```python
# load data
data = pd.read_csv('data/spam.csv', encoding='latin-1')
# Keeping only the neccessary columns
data = data[['v2','v1']]

data['v2'] = data['v2'].apply(lambda x: x.lower())
data['v2'] = data['v2'].apply((lambda x: re.sub('[^a-zA-z0-9\s]', '', x)))
data.head()
```

```python
labelencoder = LabelEncoder()
integer_encoded = labelencoder.fit_transform(data['v1'])
y = to_categorical(integer_encoded)

X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.33, random_state=42)
batch_size = 32

model = createmodel()
model.fit(X_train, Y_train,  epochs = 5, batch_size=batch_size, verbose=2)
score, acc = model.evaluate(X_test, Y_test, verbose=2, batch_size=batch_size)
print(model.metrics_names[0], ":", score)
print(model.metrics_names[1], ":", acc)
```

[question3-complete code source](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP5/question3.ipynb)
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP5/documentation/code3.JPG)

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP5/documentation/out3.JPG)
