import pandas as pd
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,classification_report

data = pd.read_csv("spam.csv",encoding="latin-1")
data = data[['v1','v2']]
data.columns = ['label','message']
data['label'] = data['label'].map({'spam':1,'ham':0})

X_train, X_test, y_train, y_test = train_test_split(data['message'],data['label'],test_size=0.2,random_state=42)

vectorizer = CountVectorizer()
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec,y_train)
y_pred = model.predict(X_test_vec)

print("Accuracy:",accuracy_score(y_test,y_pred))
print(classification_report(y_test,y_pred))

pickle.dump(model, open("model/spam_model.pkl","wb"))
pickle.dump(vectorizer,open("model/vectorizer.pkl","wb"))