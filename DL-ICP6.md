Source Code used for this ICP:
https://umkc.box.com/s/l8ur55nwzrcs8ligh6fqm5yfmg0ea7ov 

1. Add one more hidden layer to autoencoder
2. Do the prediction on the test data and then visualize one of the reconstructed version of that test data. Also, visualize the same test data before reconstruction using Matplotlib
3. Repeat the question 2 on the denoisening autoencoder
4. plot loss and accuracy using the history object

### Bonus question
Visualize the compressed version of data in the middle layer

### 1. Add one more hidden layer to autoencoder
```python
# "encoded" is the encoded representation of the input
encoded = Dense(encoding_dim, activation='relu')(input_img)
# add layer
added_layer = Dense(32, activation='relu')(encoded)
```
```python
# "decoded" is the lossy reconstruction of the input
decoded_layer = Dense(8 * encoding_dim, activation='relu')(added_layer)
decoded = Dense(784, activation='sigmoid')(decoded_layer)```
```

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP6/Documentation/out11.JPG)



### 2. Do the prediction on the test data and then visualize one of the reconstructed version of that test data. Also, visualize the same test data before reconstruction using Matplotlib
```python
# prediction on test data
pred = autoencoder.predict(x_test)
encod_img = encoder.predict(x_test)
decod_img = decoder.predict(encod_img)
```
```python
# visualization on test data and 
plt.imshow(x_test[0].reshape(28,28))
plt.show()

# visualize on the rconstruction
plt.imshow(pred[0].reshape(28, 28))
plt.show()

#Bonus question
# visualize the compressed in hidden layer
plt.imshow(encod_img[0].reshape(16,2))
plt.show
```
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP6/Documentation/out12.JPG)
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP6/Documentation/out13.JPG)




### 3. Repeat the question 2 on the denoisening autoencoder

```python
# Prediction
prediction = autoencoder.predict(x_test_noisy[1].reshape(1,784))
encoded_imgs = encoder.predict(x_test_noisy)
decoded_imgs = decoder.predict(encoded_imgs)
```

```python
# visualize one of the reconstructed version of that test data. Also, visualize the same test data before reconstruction using Matplotlib
 
n = 10  # how many digits we will display
plt.figure(figsize=(20, 4))
for i in range(n):
    # display original
    ax = plt.subplot(4, n, i + 1)
    plt.imshow(x_test[i].reshape(28, 28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

    ax = plt.subplot(4, n, i + 1 + n)
    plt.imshow(x_test_noisy[i].reshape(28, 28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
   
    # display reconstruction
    ax = plt.subplot(4, n, i + 1 + n + n + n)
    plt.imshow(decoded_imgs[i].reshape(28, 28))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
    
    
     #BONUS QUESTION
    # visualize encoded 
    ax = plt.subplot(4, n, i + 1 + n + n)
    plt.imshow(encoded_imgs[i].reshape(16, 2))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)

plt.show()
```

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP6/Documentation/out22.JPG)

### 4. plot loss and accuracy using the history object

```python
# plot the loss and accuracy
# history for accuracy
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title('accuracy model')
plt.ylabel('accuracy')
plt.xlabel('number of epochs')
plt.legend(['train', 'test'], loc='upper left')
plt.show()
# history for loss
plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title('loss model')
plt.ylabel('loss')
plt.xlabel('number of epochs')
plt.legend(['train', 'test'], loc='upper left')
plt.show()
```
**autoencoder Output **

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP6/Documentation/out14.JPG)

**denosing encoder output**

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP6/Documentation/out23.JPG)


### BONUS
Visualize the compressed version of the data in the middle layer

autoencoder

```python
#Bonus question
# visualize the compressed in hidden layer
plt.imshow(encod_img[0].reshape(16,2))
plt.show
```
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP6/Documentation/out13.JPG)


denosing autoencoder:

```python
 #BONUS QUESTION
    # visualize encoded 
    ax = plt.subplot(4, n, i + 1 + n + n)
    plt.imshow(encoded_imgs[i].reshape(16, 2))
    plt.gray()
    ax.get_xaxis().set_visible(False)
    ax.get_yaxis().set_visible(False)
```


