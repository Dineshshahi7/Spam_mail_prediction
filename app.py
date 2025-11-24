import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# MUST BE FIRST STREAMLIT COMMAND
st.set_page_config(page_title="Spam Email Classifier", layout="wide")

# -----------------------------
# Load and Train Model (Once)
# -----------------------------
@st.cache_resource
def load_model():
    # Load your CSV dataset
    df = pd.read_csv('mail_data.csv')
    df = df.where((pd.notnull(df)), '')

    # Label encoding
    df.loc[df['Category'] == 'spam', 'Category'] = 0
    df.loc[df['Category'] == 'ham', 'Category'] = 1

    X = df['Message']
    y = df['Category'].astype(int)

    # TF-IDF Vectorizer
    vectorizer = TfidfVectorizer(stop_words='english', lowercase=True)
    X_vectors = vectorizer.fit_transform(X)

    # Model training
    model = LogisticRegression()
    model.fit(X_vectors, y)

    return model, vectorizer


model, vectorizer = load_model()

# -----------------------------
# Streamlit UI
# -----------------------------
st.title("📧 Spam Email Detection App")
st.write("Enter any email/message below and the app will predict whether it is **Spam** or **Not Spam**.")

st.markdown("---")

# User input box
user_input = st.text_area(
    "✍️ Write or paste the email content here:",
    height=200,
    placeholder="Example: 'Congratulations! You won a free iPhone. Click here to claim your prize'"
)

# Prediction Button
if st.button("🔍 Predict"):
    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text before prediction.")
    else:
        # Transform input text
        transformed_input = vectorizer.transform([user_input])

        # Predict
        prediction = model.predict(transformed_input)[0]

        # Show result
        if prediction == 1:
            st.success("✅ This is **NOT Spam** (Ham).")
        else:
            st.error("🚨 This is **SPAM**!")

        st.markdown("---")
        st.info("🔎 Model: Logistic Regression  |  Vectorizer: TF-IDF")

# Footer
st.markdown("### Made with ❤️ by Dinesh • Powered by Machine Learning")
