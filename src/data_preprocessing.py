import pandas as pd
import re
import nltk
from nltk.corpus import stopwords

# Download stopwords (first time only)
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

# Load dataset
df = pd.read_csv("data/social_data.csv")

# Clean text
df["clean_text"] = df["text"].apply(clean_text)

# Save cleaned data
df.to_csv("data/cleaned_data.csv", index=False)

print("✅ Data cleaned and saved!")