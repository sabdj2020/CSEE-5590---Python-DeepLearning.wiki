**Question1:** In the code provided there are three mistake which stop the code to get run successfully; find those mistakes and explain why they need to be corrected to be able to get the code run <br>

**Question2:** Add embedding layer to the model, did you experience any improvement?<br>

**Question3:** Apply the code on 20_newsgroup data set we worked in the previous classes

**Bonus question1:** Plot the loss and accuracy using history object <br>

**Bonus question2:** Predict over one sample of data and check what will be the prediction for that


### Question1:In the code provided there are three mistake which stop the code to get run successfully; find those mistakes and explain why they need to be corrected to be able to get the code run 

* change input dimension = 2000
* Changes the number of neurons of the last layer to 3 (neg, pos and unsup for thelabel target )
* Change activation function for the last layer to softmax 
```python
model.add(layers.Dense(300,input_dim=2000, activation='relu')) 
model.add(layers.Dense(3, activation='softmax'))
```
[question1-code source](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP3/question1.ipynb)
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP3/Documentation/screen/out1.JPG)
### Question2: Add embedding layer to the model, did you experience any improvement?

```python
max_review_len = max([len(s.split()) for s in sentences])
print(max_review_len)
```
2470

```python
#tokenizing data
tokenizer = Tokenizer(num_words=max_review_len)
tokenizer.fit_on_texts(sentences)
```

```python
# Number of features, getting vocabulary
input_dim = max_review_len
vocab_size = len(tokenizer.word_index) + 1
sentences = tokenizer.texts_to_sequences(sentences)
padded_docs = pad_sequences(sentences, maxlen=max_review_len)

# split data into train and test
X_train, X_test, y_train, y_test = train_test_split(padded_docs, y, test_size=0.25, random_state=1000)
```
[question2-code source](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP3/question2.ipynb)

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP3/Documentation/screen/out2.JPG)
### question3: Apply the code on 20_newsgroup data set we worked in the previous classes

```python
df = fetch_20newsgroups(subset='train', shuffle=True, categories=cats)
sentences=df.data
y=df.target
```
[question3-code source](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP3/question3.ipynb)

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP3/Documentation/screen/out3.JPG)
### Bonus question1:Plot the loss and accuracy using history object

[bonus1-code source](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP3/bonus_question1.ipynb)
```python
# Plot the accuracy using history object
# For accuracy values
plt.plot(history.history['acc'])
plt.plot(history.history['val_acc'])
plt.title('accuracy model')
plt.ylabel('accuracy')
plt.xlabel('epochs')
plt.legend(['train', 'test'], loc='upper left')
plt.show()
```

-At a certain point the accuracy in test data is increasing, and accuracy in train data is decreasing

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP3/Documentation/screen/plot1.JPG)

```python
# Plot the loss using history object

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('loss model')
plt.ylabel('loss')
plt.xlabel('epochs')
plt.legend(['train', 'test'], loc='upper left')
plt.show()
```




![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP3/Documentation/screen/plot2.JPG)


### Bonus question2: Predict over one sample of data and check what will be the prediction for that

```python
# Predict over one sample of data and check what will be the prediction for that
predict = model.predict(X_test)
print("predicted value")
print(np.argmax(predict[17]))
print("Actual value")
print(y_test[17])
```

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP3/Documentation/screen/out5.JPG)
