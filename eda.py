import pandas as pd
import matplotlib.pyplot as plt
data = pd.read_csv("spam.csv", encoding="latin-1")
data = data[['v1','v2']]
data.columns = ['label','message']
print("Shape:",data.shape)
print(data.info())
print(data.isnull().sum())
print(data['label'].value_counts())
data['label'].value_counts().plot(kind='bar',title="Spam vs Ham Distribution")
plt.show()
data['length'] = data['message'].apply(len)
print(data.groupby('label')['length'].mean())

data[data['label'] == 'spam']
data['length'].plot(kind='hist',bins=50)
plt.show()

data[data['label']== 0]
data['length'].plot(kind='hist',bins=50)
plt.show()
