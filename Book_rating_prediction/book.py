import streamlit as st
import pickle
import numpy as np
import matplotlib.pyplot as plt

# -------------------------------
# Load model and scaler
# -------------------------------
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))

# -------------------------------
# Page Config
# -------------------------------
st.set_page_config(page_title="Book Rating Predictor", page_icon="📚")

# -------------------------------
# Title
# -------------------------------
st.title("📚 Book Rating Prediction System")
st.markdown("Predict how well a book will perform based on details ⭐")

# -------------------------------
# Sidebar Inputs
# -------------------------------
st.sidebar.header("📥 Enter Book Details")

def user_input():
    reviews = st.sidebar.number_input("Number of Reviews", min_value=0, value=1000)
    price = st.sidebar.number_input("Price ($)", min_value=0, value=10)
    year = st.sidebar.number_input("Year", min_value=2009, max_value=2025, value=2018)
    genre = st.sidebar.selectbox("Genre", ["Fiction", "Non Fiction"])

    genre_val = 0 if genre == "Fiction" else 1

    return reviews, price, year, genre_val, genre

reviews, price, year, genre_val, genre_name = user_input()

# -------------------------------
# Book Description
# -------------------------------
st.subheader("📖 Book Description")

if genre_name == "Fiction":
    st.write("Fiction books contain imaginary stories, characters, and creative narratives.")
else:
    st.write("Non-Fiction books are based on real facts, knowledge, and real-world information.")

# -------------------------------
# Display Input in Columns
# -------------------------------
st.subheader("📥 Input Summary")

col1, col2 = st.columns(2)

with col1:
    st.write(f"📊 Reviews: {reviews}")
    st.write(f"💰 Price: ${price}")

with col2:
    st.write(f"📅 Year: {year}")
    st.write(f"📚 Genre: {genre_name}")

# -------------------------------
# Prediction
# -------------------------------
if st.button("🔮 Predict Rating"):

    input_data = np.array([[reviews, price, year, genre_val]])
    input_scaled = scaler.transform(input_data)

    prediction = model.predict(input_scaled)
    rating = round(prediction[0], 2)

    st.subheader("⭐ Prediction Result")

    # Progress bar
    st.progress(min(int(rating * 20), 100))
    st.success(f"Predicted Rating: {rating} / 5")

    # -------------------------------
    # Rating Interpretation
    # -------------------------------
    if rating >= 4:
        st.success("🔥 Excellent Book! Highly Recommended")
    elif rating >= 3:
        st.info("👍 Good Book")
    elif rating >= 2:
        st.warning("⚠️ Average Book")
    else:
        st.error("❌ Poor Rating")

    # -------------------------------
    # Small Graph
    # -------------------------------
    st.subheader("📊 Visualization")

    features = ["Reviews", "Price", "Year", "Genre"]
    values = [reviews, price, year, genre_val]

    fig, ax = plt.subplots()
    ax.bar(features, values)
    ax.set_title("Input Features Overview")

    st.pyplot(fig)

# -------------------------------
# Reset Button
# -------------------------------
if st.button("🔄 Reset"):
    st.rerun()

# -------------------------------
# Info Section
# -------------------------------
st.markdown("---")
st.info("This prediction is based on machine learning model trained on book data.")

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.write("Developed for Project 📊")