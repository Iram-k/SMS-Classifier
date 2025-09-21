import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Title
st.title("📨 SMS Spam Classifier")

# Load dataset
@st.cache_data
def load_data(csv_path='spam.csv'):
    df = pd.read_csv(csv_path, encoding='latin-1')

    # Pick first two columns and rename
    df = df.iloc[:, :2]
    df.columns = ['label', 'message']

    # Map labels to binary
    df['label'] = df['label'].map({'ham': 0, 'spam': 1})
    return df

df = load_data()

# Train model
@st.cache_data
def train_model(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df['message'], df['label'], test_size=0.2, random_state=42
    )
    vectorizer = TfidfVectorizer(stop_words='english')
    X_train_vec = vectorizer.fit_transform(X_train)
    model = MultinomialNB()
    model.fit(X_train_vec, y_train)
    return model, vectorizer

model, vectorizer = train_model(df)

# Input from user
user_input = st.text_area("Type your SMS message here:")

# Prediction
if st.button("Predict"):
    if user_input.strip() != "":
        input_vec = vectorizer.transform([user_input])
        prediction = model.predict(input_vec)[0]
        probability = model.predict_proba(input_vec)[0]

        if prediction == 1:
            st.error(f"⚠️ This message is likely SPAM! (Confidence: {probability[1]*100:.2f}%)")
        else:
            st.success(f"✅ This message is HAM (Not Spam) (Confidence: {probability[0]*100:.2f}%)")
    else:
        st.warning("Please enter a message to classify.")
