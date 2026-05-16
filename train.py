import pandas as pd
import pickle
from preprocess import clean_text
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer

# load
df = pd.read_csv("data/tweets.csv")

# keep only required columns
df = df[['text', 'sentiment']]

# drop missing values
df.dropna(inplace=True)

# clean text
df['cleaned'] = df['text'].apply(clean_text)

# features
vectorizer = TfidfVectorizer(max_features=5000)
X = vectorizer.fit_transform(df['cleaned'])
y = df['sentiment']

# split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# model
model = MultinomialNB()
model.fit(X_train, y_train)

# accuracy check (IMPORTANT for your report)
accuracy = model.score(X_test, y_test)
print(f"Accuracy: {accuracy:.2f}")

# save
pickle.dump((model, vectorizer), open("model/model.pkl", "wb"))

print("Model trained and saved")