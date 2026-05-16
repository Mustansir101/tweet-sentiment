import streamlit as st
import pandas as pd
import pickle
import matplotlib.pyplot as plt
from collections import Counter
from preprocess import clean_text

# Load model
model, vectorizer = pickle.load(open("model/model.pkl", "rb"))

# Load dataset
df = pd.read_csv("data/tweets.csv")
df = df[['text', 'sentiment']]
df.dropna(inplace=True)

# Add word count feature
df['word_count'] = df['text'].apply(lambda x: len(str(x).split()))

# Sidebar Navigation
st.sidebar.title("Navigation")

section = st.sidebar.radio(
    "Go to",
    ["Overview", "EDA", "Predict"]
)

# TITLE
st.title("Tweet Sentiment Classification")

# OVERVIEW SECTION
if section == "Overview":
    st.subheader("Dataset Overview")

    sentiment_counts = df['sentiment'].value_counts()

    # Bar Chart
    st.subheader("Sentiment Distribution")
    st.bar_chart(sentiment_counts)

    # Pie Chart
    st.subheader("Sentiment Breakdown")
    fig, ax = plt.subplots()
    ax.pie(sentiment_counts, labels=sentiment_counts.index, autopct='%1.1f%%')
    ax.axis('equal')
    st.pyplot(fig)

    # Sample Data
    st.subheader("Sample Tweets")
    st.write(df.sample(5))


# EDA SECTION
elif section == "EDA":
    st.subheader("Tweet Length Distribution")

    fig, ax = plt.subplots()
    ax.hist(df['word_count'], bins=30)
    ax.set_xlabel("Word Count")
    ax.set_ylabel("Frequency")
    st.pyplot(fig)

    # Length by Sentiment
    st.subheader("Tweet Length by Sentiment")

    fig, ax = plt.subplots()
    for sentiment in df['sentiment'].unique():
        subset = df[df['sentiment'] == sentiment]
        ax.hist(subset['word_count'], bins=30, alpha=0.5, label=sentiment)

    ax.legend()
    ax.set_xlabel("Word Count")
    ax.set_ylabel("Frequency")
    st.pyplot(fig)

    # Most Common Words
    st.subheader("Most Common Words")

    all_words = " ".join(df['text']).lower().split()
    common_words = Counter(all_words).most_common(10)

    words = [w[0] for w in common_words]
    counts = [w[1] for w in common_words]

    fig, ax = plt.subplots()
    ax.bar(words, counts)
    ax.set_xticklabels(words, rotation=45)
    st.pyplot(fig)

    # Words by Sentiment
    st.subheader("Top Words by Sentiment")

    selected = st.selectbox(
        "Choose sentiment",
        df['sentiment'].unique()
    )

    subset = df[df['sentiment'] == selected]

    words = " ".join(subset['text']).lower().split()
    common = Counter(words).most_common(10)

    w = [i[0] for i in common]
    c = [i[1] for i in common]

    fig, ax = plt.subplots()
    ax.bar(w, c)
    ax.set_xticklabels(w, rotation=45)
    st.pyplot(fig)


# PREDICTION SECTION
elif section == "Predict":
    st.subheader("Try Your Own Tweet")
    tweet = st.text_area("Enter a tweet:")

    if st.button("Predict"):
        if tweet.strip() == "":
            st.warning("Please enter some text")
        else:
            cleaned = clean_text(tweet)
            vector = vectorizer.transform([cleaned])

            prediction = model.predict(vector)[0]
            proba = model.predict_proba(vector)
            confidence = max(proba[0])

            # Output styling
            if prediction == "positive":
                st.success(f"Sentiment: {prediction}")
            elif prediction == "negative":
                st.error(f"Sentiment: {prediction}")
            else:
                st.warning(f"Sentiment: {prediction}")

            st.write(f"Confidence: {confidence:.2f}")

            st.subheader("Processed Tweet")

            if tweet:
                st.write("Cleaned Text:", clean_text(tweet))

            # Probability Chart
            st.subheader("Prediction Probabilities")

            proba_dict = dict(zip(model.classes_, proba[0]))

            fig, ax = plt.subplots()
            ax.bar(proba_dict.keys(), proba_dict.values())
            ax.set_ylabel("Probability")
            st.pyplot(fig)