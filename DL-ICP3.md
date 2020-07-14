**Question1:** In the code provided there are three mistake which stop the code to get run successfully; find those mistakes and explain why they need to be corrected to be able to get the code run <br>

**Question2:** Add embedding layer to the model, did you experience any improvement?<br>

**Question3:** Apply the code on 20_newsgroup data set we worked in the previous classes

**Bonus question1:** Plot the loss and accuracy using history object <br>

**Bonus question2:** Predict over one sample of data and check what will be the prediction for that

**Bonus question3:** Plot loss and accuracy in Tensorboard

### Question1:In the code provided there are three mistake which stop the code to get run successfully; find those mistakes and explain why they need to be corrected to be able to get the code run 

* change input dimension = 2000
* Changes the number of neurons of the last layer to 3 (neg, pos and unsup for thelabel target )
* Change activation function for the last layer to softmax 
```python
model.add(layers.Dense(300,input_dim=2000, activation='relu')) 
model.add(layers.Dense(3, activation='softmax'))
```
### Question2: Add embedding layer to the model, did you experience any improvement?

