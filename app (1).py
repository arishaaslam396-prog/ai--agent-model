import streamlit as st
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier

st.set_page_config(page_title="AI Model", page_icon="🌸")


@st.cache_resource
def train_model():
    data = load_iris()
    model = RandomForestClassifier(random_state=42).fit(data.data, data.target)
    return model, data.target_names


model, names = train_model()

st.title("🌸 Iris Flower Predictor")
st.write("Flower ki measurements dalein aur AI model batayega ke ye kaun si qism hai.")

a = st.number_input("Sepal length (cm)", 0.0, 10.0, 5.0)
b = st.number_input("Sepal width (cm)", 0.0, 10.0, 3.0)
c = st.number_input("Petal length (cm)", 0.0, 10.0, 4.0)
d = st.number_input("Petal width (cm)", 0.0, 10.0, 1.0)

if st.button("Predict"):
    pred = model.predict([[a, b, c, d]])[0]
    st.success(f"Prediction: {names[pred]}")
