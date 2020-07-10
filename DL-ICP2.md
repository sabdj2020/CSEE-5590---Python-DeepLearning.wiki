### TASKS:
1. using the history object in the source code, plot the loss and accuracy for both training data and validation data. 
2. plot one of the images in the test data, and then do inferencing to check what is the prediction of the model on that single image in the test data
3. We had used 2 hidden layers and relu activation. Try to change the number of hidden layer and the activation to tanh or sigmoid and see what happens

### import libraries
```python
# import libraries
from keras import Sequential
from keras.datasets import mnist
import numpy as np
from keras.layers import Dense
from keras.utils import to_categorical
```
### Loading data and plotting the digit
```python
# Loading data and plotting the digit
(train_images,train_labels),(test_images, test_labels) = mnist.load_data()
#display the first image in the training data
plt.imshow(train_images[0,:,:],cmap='gray')
plt.title('Ground Truth : {}'.format(train_labels[0]))
# plt.show()
```

### output

### Processing the data

```python
# Processing the data
#1. convert each image of shape 28*28 to 784 dimensional which will be fed to the network as a single feature
dimData = np.prod(train_images.shape[1:])
train_data = train_images.reshape(train_images.shape[0],dimData)
test_data = test_images.reshape(test_images.shape[0],dimData)
#convert data to float and scale values between 0 and 1
train_data.astype('float')
test_data.astype('float')
#scale data
train_data //=255
test_data //=255
#change the labels frominteger to one-hot encoding
train_labels_one_hot = to_categorical(train_labels)
test_labels_one_hot = to_categorical(test_labels)
```
### creating network
```python
#creating network
model = Sequential()
model.add(Dense(512, activation='relu', input_shape=(dimData,)))
model.add(Dense(512, activation='relu'))
model.add(Dense(10, activation='softmax'))
model.compile(optimizer='rmsprop', loss='categorical_crossentropy', metrics=['accuracy'])
history = model.fit(train_data, train_labels_one_hot, batch_size=256, epochs=20, verbose=1,
          validation_data=(test_data, test_labels_one_hot))
```

### Evaluating the model

```python
# Evaluation
predict1 = model.predict_classes(test_data[[0], :])
print(predict1)
[test_loss, test_acc] = model.evaluate(test_data, test_labels_one_hot)

print("Evaluation result on Test Data : Loss = {}, accuracy = {}".format(test_loss, test_acc))
print("*********************************")
print(history.history.keys())
```

### Task1: using the history object "**history**" in the source code, plot the loss and accuracy for both training data and validation data. 
### Training loss vs validation loss

```python
# using history object for plotting loss
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('model loss')
plt.ylabel('loss')
plt.xlabel('num of epoch')
plt.legend(['train', 'test'], loc='upper left')
plt.show()
```
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP2/Documentation/output1.JPG)

### training Accuracy vs validation Accuracy
```python
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('model accuracy')
plt.ylabel('accuracy')
plt.xlabel('numer of epochs')
plt.legend(['train', 'test'], loc='upper left')
plt.show()
```
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP2/Documentation/output2.JPG)

### Task2: plot one of the images in the test data, and then do inferencing to check what is the prediction of the model on that single image in the test data

```python
# question 2
plt.imshow(test_images[10, :, :], cmap='gray')
plt.title('Ground Truth : {}'.format(test_labels[0]))
plt.show()
prediction = model.predict_classes(test_data[[10], :])
print("prediction in the test data: ", prediction)
[test_loss, test_acc] = model.evaluate(test_data, test_labels_one_hot)
print("Testing data Evaluation : Loss = {}, accuracy = {}".format(test_loss, test_acc))
```
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP2/Documentation/output3.JPG)
### Task3:We had used 2 hidden layers and relu activation. Try to change the number of hidden layer and the activation to tanh or sigmoid and see what happens

```python
#creating network

# change the number of hidden layer and the activation to tanh or sigmoid and see what happens
 
model = Sequential()
model.add(Dense(512, activation='tanh', input_shape=(dimData,)))
model.add(Dense(512, activation='tanh'))
model.add(Dense(512, activation='tanh'))
model.add(Dense(512, activation='tanh'))
model.add(Dense(512, activation='tanh'))
model.add(Dense(512, activation='tanh'))
model.add(Dense(10, activation='softmax'))
model.compile(optimizer='rmsprop', loss='categorical_crossentropy', metrics=['accuracy'])
history = model.fit(train_data, train_labels_one_hot, batch_size=256, epochs=20, verbose=1,
          validation_data=(test_data, test_labels_one_hot))

```

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP2/Documentation/output4.JPG)

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP2/Documentation/output5.JPG)
### Task4:We had used 2 hidden layers and relu activation. Try to change the number of hidden layer and the activation to tanh or sigmoid and see what happens

I removed the scaling step

```python
# Processing the data
#1. convert each image of shape 28*28 to 784 dimensional which will be fed to the network as a single feature
dimData = np.prod(train_images.shape[1:])
train_data = train_images.reshape(train_images.shape[0],dimData)
test_data = test_images.reshape(test_images.shape[0],dimData)
#convert data to float and scale values between 0 and 1
train_data.astype('float')
test_data.astype('float')

#Run the same code without scaling the images, how the accuracy changes? I commented the scaling step
#scale data
#train_data //=255
#test_data //=255
#change the labels frominteger to one-hot encoding
train_labels_one_hot = to_categorical(train_labels)
test_labels_one_hot = to_categorical(test_labels)
```


![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP2/Documentation/output6.JPG)

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP2/Documentation/output7.JPG)