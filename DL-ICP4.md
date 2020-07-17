### Question1: Creating a model and add to the model and see performance of new model compared to the model in this below link:
Source Code: 
https://umkc.box.com/s/0jkz2eljon8v374xgy1f6b4ooni0bx3t


```python
# QUESTION1: 
# sequential model
model = Sequential()

# Convolutional input layer, 32 feature maps with a size of 3×3 and a rectifier activation function.
model.add(Conv2D(32, (3, 3), input_shape=(32, 32, 3), padding='same', activation='relu', kernel_constraint=maxnorm(3)))

# Dropout layer at 20%.
model.add(Dropout(0.2))

# Convolutional layer, 32 feature maps with a size of 3×3 and a rectifier activation function.
model.add(Conv2D(32, (3, 3), activation='relu', padding='same', kernel_constraint=maxnorm(3)))

# Max Pool layer with size 2×2.
model.add(MaxPooling2D(pool_size=(2, 2)))

# Convolutional layer, 64 feature maps with a size of 3×3 and a rectifier activation function.
model.add(Conv2D(64, (3, 3), padding='same', activation='relu', kernel_constraint=maxnorm(3)))

 # Dropout layer at 20%.
model.add(Dropout(0.2))

# Convolutional layer, 64 feature maps with a size of 3×3 and a rectifier activation function.
model.add(Conv2D(64, (3, 3), activation='relu', padding='same', kernel_constraint=maxnorm(3)))

# Max Pool layer with size 2×2.
model.add(MaxPooling2D(pool_size=(2, 2)))

#Convolutional layer, 128 feature maps with a size of 3×3 and a rectifier activation function.
model.add(Conv2D(128, (3, 3), padding='same', activation='relu', kernel_constraint=maxnorm(3)))

# Dropout layer at 20%.
model.add(Dropout(0.2))

# Convolutional layer,128 feature maps with a size of 3×3 and a rectifier activation function.
model.add(Conv2D(128, (3, 3), activation='relu', padding='same', kernel_constraint=maxnorm(3)))

#  Max Pool layer with size 2×2.
model.add(MaxPooling2D(pool_size=(2, 2)))

#  Flatten layer.
model.add(Flatten())

# Dropout layer at 20%.
model.add(Dropout(0.2))

# Fully connected layer with 1024 units and a rectifier activation function.
model.add(Dense(1024, activation='relu', kernel_constraint=maxnorm(3)))

# Dropout layer at 20%.
model.add(Dropout(0.2))

# Fully connected layer with 512 units and a rectifier activation function.
model.add(Dense(512, activation='relu', kernel_constraint=maxnorm(3)))

# Dropout layer at 20%.
model.add(Dropout(0.2))

# Fully connected output layer with 10 units and a softmax activation function
model.add(Dense(num_classes, activation='softmax'))

```

### fit and Evaluate the model?

```python
# Compile model
epochs = 2
lrate = 0.01
decay = lrate/epochs
sgd = SGD(lr=lrate, momentum=0.9, decay=decay, nesterov=False)
model.compile(loss='categorical_crossentropy', optimizer=sgd, metrics=['accuracy'])
print(model.summary())
# Fit the model
model.fit(X_train, y_train, validation_data=(X_test, y_test), epochs=epochs, batch_size=128)
# save the model
model.save('cifar10.h5')
# Final evaluation of the model
model = load_model('cifar10.h5')
scores = model.evaluate(X_test, y_test, verbose=0)
print("Accuracy: %.2f%%" % (scores[1]*100))
```

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP4/Documentation/out1.JPG)

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP4/Documentation/out2.JPG)



Did the performance change? yes


### predict the first 4 image of the test data. Then, print the actual label for those 4 images (label means the probability associated with them) to check if the model predicted correctly or not

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP4/Documentation/code2.JPG)

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP4/Documentation/out3.JPG)

### Visualize Loss and Accuracy using the history object

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP4/Documentation/code3.JPG)

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP4/Documentation/output-plot-acc.JPG)

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/DL-ICP4/Documentation/output-plot-loss.JPG)



