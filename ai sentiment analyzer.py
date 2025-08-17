import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score
data = {
    'review': [
        'I love this product',
        'Worst experience ever',
        'Not bad, could be better',
        'Absolutely fantastic!',
        'I hate it',
        'It was okay, not great',
        'Very good, I am happy',
        'Terrible service',
        'I am not satisfied',
        'Just perfect!'
    ],
    'sentiment': [
        'positive',
        'negative',
        'neutral',
        'positive',
        'negative',
        'neutral',
        'positive',
        'negative',
        'negative',
        'positive'
    ]
}
df = pd.DataFrame(data)
X = df['review']
y = df['sentiment']
vectorizer = CountVectorizer()
X_vectorized = vectorizer.fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_vectorized, y, test_size=0.3, random_state=42)
model = MultinomialNB()
model.fit(X_train,y_train)
def predict_sentiment(text):
    text_vector = vectorizer.transform([text])
    prediction = model.predict(text_vector)
    return prediction[0]
# Example
print(predict_sentiment("This is amazing"))
print(predict_sentiment("I don't like it"))
import matplotlib.pyplot as plt
labels = y_test
predictions=y_train
''' Count matches
correct = (labels == predictions)
plt.bar(['Correct', 'Incorrect'], [correct.sum(), (~correct).sum()])
plt.title("Model Performance")
plt.show()'''
