import streamlit as st
from caption_generator import generate_caption
from llm_caption import social_caption
from PIL import Image

st.title("Image Caption Generator")

uploaded_file = st.file_uploader("Upload Image", type=["jpg","png"])

if uploaded_file:

    image = Image.open(uploaded_file)
    st.image(image)

    with open("temp.jpg", "wb") as f:
        f.write(uploaded_file.getbuffer())

    base_caption = generate_caption("temp.jpg")

    social = social_caption(base_caption)

    st.subheader("Detailed Caption")
    st.write(base_caption)

    st.subheader("Social Media Caption")
    st.write(social)