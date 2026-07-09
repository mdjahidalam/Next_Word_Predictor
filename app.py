import streamlit as st

# ------------------------------
# Page Configuration (Must be First Streamlit Command)
# ------------------------------
st.set_page_config(
    page_title="Next Word Prediction",
    page_icon="🧠",
    layout="centered"
)

import pickle
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# ------------------------------
# Load Model, Tokenizer, Max Length
# ------------------------------
@st.cache_resource
def load_resources():
    model = load_model("lstm_model.h5")

    with open("tokenizer.pkl", "rb") as f:
        tokenizer = pickle.load(f)

    with open("max_len.pkl", "rb") as f:
        max_len = pickle.load(f)

    return model, tokenizer, max_len


model, tokenizer, max_len = load_resources()

# ------------------------------
# Prediction Function
# ------------------------------
def predict_next_word(text):
    # Convert text into sequence
    sequence = tokenizer.texts_to_sequences([text])[0]

    # Padding
    sequence = pad_sequences(
        [sequence],
        maxlen=max_len - 1,
        padding="pre"
    )

    # Prediction
    prediction = model.predict(sequence, verbose=0)

    # Get index of highest probability
    predicted_index = np.argmax(prediction)

    # Convert index back to word
    for word, index in tokenizer.word_index.items():
        if index == predicted_index:
            return word

    return "Word not found"


# ------------------------------
# Streamlit UI
# ------------------------------
st.title("🧠 Next Word Prediction using LSTM")

st.write(
    "Enter a sentence below and the trained LSTM model will predict the **next word**."
)

user_input = st.text_input(
    "✍️ Enter Text",
    placeholder="Example: I love"
)

if st.button("Predict Next Word"):

    if user_input.strip() == "":
        st.warning("⚠️ Please enter some text.")

    else:
        next_word = predict_next_word(user_input)

        st.success(f"### ✅ Predicted Next Word: **{next_word}**")


# ------------------------------
# Footer
# ------------------------------
st.markdown("---")
st.caption("🚀 Built using TensorFlow, LSTM and Streamlit")