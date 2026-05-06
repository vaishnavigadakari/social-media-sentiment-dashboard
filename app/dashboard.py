import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("models/sentiment_model.pkl")
vectorizer = joblib.load("models/vectorizer.pkl")

st.title("📊 Social Media Sentiment Analysis")

# User input
user_input = st.text_area("Enter a social media post:")

if st.button("Analyze"):
    vector = vectorizer.transform([user_input])
    prediction = model.predict(vector)[0]
    st.success(f"Sentiment: {prediction}")

# Show dataset
st.subheader("Dataset Preview")
df = pd.read_csv("data/cleaned_data.csv")
st.write(df.head())

# Show chart
st.subheader("Sentiment Distribution")
st.bar_chart(df["label"].value_counts())