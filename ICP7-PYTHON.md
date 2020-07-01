**task1**
1. Change the classifier in the given code to
* SVM and see how accuracy changes
* change the tfidf vectorizer to use bigram and see how the accuracy changes TfidfVectorizer(ngram_range=(1,2))
* Set argument stop_words='english' and see how accuracy changes.

```python
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn import metrics
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.svm import LinearSVC

# reading the data
train = fetch_20newsgroups(subset='train', shuffle=True)
test = fetch_20newsgroups(subset='test', shuffle=True)

# feature engineering step--raw text data will be transformed into feature vectors. TF-IDF score represents the relative importance of a term in the document
tfidf_Vect = TfidfVectorizer(ngram_range=(1, 2), stop_words='english') # (1,2) means unigram and bigram
X_train_tfidf = tfidf_Vect.fit_transform(train.data)

# transformation of the test data using transform
X_test_tfidf = tfidf_Vect.transform(test.data)

# Model Building ---train a classifier using the features created in the previous step.
classifier = MultinomialNB()
classifier.fit(X_train_tfidf, train.target)
# evaluate the model
predicted = classifier.predict(X_test_tfidf)

score = metrics.accuracy_score(test.target, predicted)
print("Multinomial NB classifier model accuracy is: ", score)

# create svm using LinearSVC()
svm = LinearSVC()

# train the model using fit() method
svm.fit(X_train_tfidf, train.target)

# Evaluation of the model
predicted = svm.predict(X_test_tfidf)
# print the accuracy score for the SVM model
svm_score = metrics.accuracy_score(test.target, predicted)
print("svm model accuracy is: ", svm_score)
```

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP7/Documentation/screen/output1.JPG)

**task2**

2. Extract data using BeautifulSoup from the given url https://en.wikipedia.org/wiki/Google and parse it from html to text format
3. Save it in input.txt
```python
from bs4 import BeautifulSoup
import urllib.request

def file():
    file_input = open('input.txt', 'a+', encoding='utf-8')
    return file_input
# extracting data from html file using Beautiful Soup Library
def get_text_url():
    url = "https://en.wikipedia.org/wiki/Google"
    text = urllib.request.urlopen(url)  # get the url
    bsoup = BeautifulSoup(text, "html.parser")   # parse the html page using BeatifulSoup
    content = bsoup.find('div', {'class': 'mw-parser-output'})   # find all the div with class name
    file_input.write(str(content.text))  # write the cleaned text into a file

if __name__ == '__main__':
    print("create the input file.....")
    file_input = file()     # call the function that create the file
    get_text_url()      # call this function to get text from the given url and store it in the file created 

```

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP7/Documentation/screen/output2.JPG)

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP7/Documentation/screen/output22.JPG)
**task3**

4. Apply the following on the “input.txt” and show output:
* Tokenization
* POS
* Stemming
* Lemmatization 
* Trigram
* Named Entity Recognition


```python
# import libraries

import nltk
from nltk.stem import PorterStemmer
from nltk.stem import LancasterStemmer
from nltk.stem import SnowballStemmer
from nltk.stem import WordNetLemmatizer
from nltk.util import ngrams
from nltk import word_tokenize, pos_tag, ne_chunk

# read the input.text file created in previous questions
def read_file():
    sentence = open('input.txt', encoding="utf8").read()
    return sentence

def tokenization(sent):
    print("************************************ ")
    print("*********TOKENIZATION************ ")
    print("************************************ ")
# Tokenization: breaking a stream of text into tokens.
    stokens = nltk.sent_tokenize(sentence)
    wtokens = nltk.word_tokenize(sentence)

    stoken_count = 0
    for s in stokens:
        stoken_count += 1
        if stoken_count < 6:
            print("+++sent_token+++:", s)

    wtoken_count = 0
    for w in wtokens:
        wtoken_count += 1
        if wtoken_count < 6:
            print("token word:", w)

    return stokens, wtokens


def stemming(wtokens):
    print("************************************ ")
    print("*********STEMMING************ ")
    print("************************************ ")

    p_stemmer = PorterStemmer()
    l_stemmer = LancasterStemmer()
    s_stemmer = SnowballStemmer('english')

    wtoken_count = 0
    for w in wtokens:
        wtoken_count += 1
        if wtoken_count < 6:
            print(p_stemmer.stem(w), l_stemmer.stem(w), s_stemmer.stem(w))


def lemmatization(wtokens):
    print("************************************ ")
    print("*********LEMMATIZATION************ ")
    print("************************************ ")

    lemmatizer = WordNetLemmatizer()

    wtoken_count = 0
    for w in wtokens:
        wtoken_count += 1
        if wtoken_count < 6:
          print("Lemmatizer:", lemmatizer.lemmatize(w), ",    With POS=a:",
                  lemmatizer.lemmatize(w, pos="a"))


def trigram(sentence, stokens):
    print("************************************ ")
    print("*********TRIGRAM************ ")
    print("************************************ ")

    stoken_count = 0
    for s in stokens:
        stoken_count += 1
        if stoken_count < 2:
            token = nltk.word_tokenize(s)
            bigrams = list(ngrams(token, 2))
            trigrams = list(ngrams(token, 3))
            print("The TRIGRAM:", sentence[:100], "\nword_tokenize:", token, "\nbigrams:", bigrams, "\ntrigrams", trigrams)

# by categories
def ner(stokens):
    print("************************************ ")
    print("*********NAMED ENTITY RECOGNITION************ ")
    print("************************************ ")

    stoken_count = 0
    for s in stokens:
        stoken_count += 1
        if stoken_count < 3:
            print(ne_chunk(pos_tag(word_tokenize(s))))


if __name__ == '__main__':
    sentence = read_file()
    stokens, wtokens = tokenization(sentence)
    stemming(wtokens)
    lemmatization(wtokens)
    trigram(sentence, stokens)
    ner(stokens)
```

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP7/Documentation/screen/output3.JPG)

![](https://github.com/sabdj2020/CSEE-5590---Python-DeepLearning/blob/master/ICP7/Documentation/screen/output33.JPG)
