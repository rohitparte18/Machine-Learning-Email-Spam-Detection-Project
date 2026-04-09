import numpy as np
import pandas as pd

data = pd.read_csv("spam.csv")
data = data[['v1','v2']]
data.columns = ['label','message']

data['label'] = data['label'].map({'ham':0,'spam':1})

from sklearn.feature_extraction.text import CountVectorizer
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(data['message'])
y = data['label']

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

from sklearn.naive_bayes import MultinomialNB
model = MultinomialNB()
model.fit(X_train,y_train)

print("Model Accuracy:", model.score(X_test,y_test))

while True:
    text = input("Enter email (or exit): ")
    if text.lower() == 'exit':
        break
    pred = model.predict(vectorizer.transform([text]))
    print("Spam" if pred[0]==1 else "Not Spam")
