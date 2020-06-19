* **Task1:** find the correlation 
* **Task2:** Implement Naïve Bayes method using scikit-learn library
* **Task3:** Implement linear SVM method using scikit library

## Task1: find the correlation between ‘survived’ (target column) and ‘sex’ column for the Titanic use case in class
* import libraries.
* read csv file using pandas library (pd.read_csv). 
* find correlation 
### CODE:
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP4/Documentation/screen/code1.JPG)
### OUTPUT:
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP4/Documentation/screen/output1.JPG)
### Do you think we should keep this feature?
yes,we should keep this feature, because When we see the correlation between gender and survival, the correlation rate between Sex and survival is significant.

## Task2: Implement Naïve Bayes method using scikit-learn library
* Use dataset available in https://umkc.box.com/s/ea6wn1cidukan67t02j60nmp1ljln3kd 
* import libraries
* load glass data set
* select the feature column
* select the target column
* using train_test_split() to split data and create training and testing part
* using GaussianNB() to create Naïve Bayes model 
* using fit() to train data
* Evaluate the model on testing part using score and 

### CODE:
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP4/Documentation/screen/code2.JPG)
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP4/Documentation/screen/code22.JPG)

### OUTPUT:
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP4/Documentation/screen/output2.JPG)


## Task3: Implement linear SVM method using scikit library
* Use dataset available in https://umkc.box.com/s/ea6wn1cidukan67t02j60nmp1ljln3kd 
* import libraries
* load glass data set
* select the feature column
* select the target column
* using train_test_split() to split data and create training and testing part
* using LinearSVC() to create SVM model 
* using fit() to train data
* Evaluate the model on testing part using score and 

### CODE:
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP4/Documentation/screen/code3.JPG)
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP4/Documentation/screen/code32.JPG)

### OUTPUT:
![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP4/Documentation/screen/output3.JPG)
the output of the accuracy rates of the 2 algorithms shows that the Naïve Bayes algorithms has higher accuracy than Linear SVM. This is because of the nature of algorithms and the data we have and also The number of the data set available used in the modelling.
