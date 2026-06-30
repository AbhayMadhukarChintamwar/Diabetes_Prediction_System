import streamlit as st
import pickle
import numpy as np

# -------------------- PAGE CONFIG --------------------
st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

# -------------------- LOAD MODEL --------------------
model = pickle.load(open("modelforPrediction.pkl", "rb"))
scaler = pickle.load(open("StandardScaler.pkl", "rb"))

# -------------------- CUSTOM CSS --------------------
st.markdown("""
<style>

.stApp{
background:linear-gradient(to right,#0f2027,#203a43,#2c5364);
}

.main-title{
text-align:center;
font-size:42px;
font-weight:bold;
color:white;
}

.sub-title{
text-align:center;
font-size:18px;
color:#dcdcdc;
margin-bottom:30px;
}

.box{
background:white;
padding:25px;
border-radius:15px;
box-shadow:0px 0px 15px rgba(0,0,0,0.3);
}

.result-success{
background:#d4edda;
padding:20px;
border-radius:10px;
color:#155724;
font-size:22px;
font-weight:bold;
text-align:center;
}

.result-danger{
background:#f8d7da;
padding:20px;
border-radius:10px;
color:#721c24;
font-size:22px;
font-weight:bold;
text-align:center;
}

.footer{
text-align:center;
color:white;
padding-top:40px;
font-size:15px;
}

</style>
""", unsafe_allow_html=True)

# -------------------- SIDEBAR --------------------
st.sidebar.image("https://img.icons8.com/color/96/medical-doctor.png", width=90)

st.sidebar.title("🩺 Diabetes Prediction")

st.sidebar.markdown("""
### Project Information

This Machine Learning application predicts whether a patient is likely to have diabetes using Logistic Regression.

### Algorithm
- Logistic Regression

### Features
- Pregnancies
- Glucose
- Blood Pressure
- Skin Thickness
- Insulin
- BMI
- Diabetes Pedigree Function
- Age
""")

# -------------------- TITLE --------------------
st.markdown("<h1 class='main-title'>🩺 Diabetes Prediction System</h1>", unsafe_allow_html=True)

st.markdown("<p class='sub-title'>Predict Diabetes Risk Using Machine Learning</p>", unsafe_allow_html=True)

# -------------------- INPUT FORM --------------------
st.markdown("<div class='box'>", unsafe_allow_html=True)

col1, col2 = st.columns(2)

with col1:

    pregnancies = st.number_input(
        "Pregnancies",
        0,
        20,
        1
    )

    glucose = st.number_input(
        "Glucose",
        0.0,
        300.0,
        120.0
    )

    blood_pressure = st.number_input(
        "Blood Pressure",
        0.0,
        200.0,
        70.0
    )

    skin_thickness = st.number_input(
        "Skin Thickness",
        0.0,
        100.0,
        20.0
    )

with col2:

    insulin = st.number_input(
        "Insulin",
        0.0,
        900.0,
        80.0
    )

    bmi = st.number_input(
        "BMI",
        0.0,
        70.0,
        25.0
    )

    diabetes_pedigree = st.number_input(
        "Diabetes Pedigree Function",
        0.000,
        3.000,
        0.470,
        format="%.3f"
    )

    age = st.number_input(
        "Age",
        1,
        120,
        30
    )

st.write("")

predict = st.button("🔍 Predict Diabetes", use_container_width=True)

st.markdown("</div>", unsafe_allow_html=True)

# -------------------- PREDICTION --------------------
if predict:

    data = np.array([[pregnancies,
                      glucose,
                      blood_pressure,
                      skin_thickness,
                      insulin,
                      bmi,
                      diabetes_pedigree,
                      age]])

    data = scaler.transform(data)

    prediction = model.predict(data)

    st.write("")

    if prediction[0] == 1:

        st.markdown("""
        <div class='result-danger'>
        ⚠️ High Risk of Diabetes
        </div>
        """, unsafe_allow_html=True)

    else:

        st.markdown("""
        <div class='result-success'>
        ✅ Low Risk of Diabetes
        </div>
        """, unsafe_allow_html=True)

# -------------------- FOOTER --------------------
st.markdown("""
<div class='footer'>
Made  ❤️ with Abhay 
</div>
            <div class='footer'>
 Logistic Regression | Machine Learning Project
</div>
""", unsafe_allow_html=True)