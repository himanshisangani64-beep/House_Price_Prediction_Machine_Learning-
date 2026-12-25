import streamlit as st   
import pandas as pd   
import joblib
import os

#Page
st.set_page_config(page_title="House Price Prediction", layout="wide")


# Main Project Directory
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Model Path
pkl_path = os.path.join(BASE_DIR, "Notebook", "House_Price.pkl")

# Dataset Path
df_path = os.path.join(BASE_DIR, "DataSet", "house_price.csv")

# Load Model
df1 = joblib.load(pkl_path)

model = df1["Model"]
features = df1["features"]
Encoder = df1["Encoder"]

# Load Dataset
df = pd.read_csv(df_path)



# App Title

st.title(" 🏡 House Price Prediction")

with st.form("Enter Data") :

    col1 , col2 ,col3 = st.columns(3)
    with col1:
        Location = st.selectbox("Location Enter ",df["Location"].unique())
        Bathrooms =  st.slider("Bathroom",max_value=int(df["Bathrooms"].max()),min_value=int(df["Bathrooms"].min()),value=2)
        Area_SqFt = st.number_input("Enter Area SqFt", min_value=int(df["Area_SqFt"].min()), step=1)
        Security = st.radio("Security",df["Security"].sort_values(ascending=True).unique(),horizontal=True)

    with col2 :
        Floor_No = st.number_input("Floor No",min_value=int(df["Floor_No"].min()),max_value=int(df["Floor_No"].max())) 
        Property_Age_Years =  st.selectbox("Property Years",df["Property_Age_Years"].sort_values(ascending=True).unique())
        st.text("Lift Check [Yes/No] ") 
        Lift = st.radio("Lift", df["Lift"].sort_values().unique(), horizontal=True) 


    with col3:  
        property = st.selectbox("property Type Enter ",df["Property_Type"].unique())
        BHK = st.selectbox("BHK",df["BHK"].sort_values(ascending=True).unique())  
        Furnishing = st.selectbox("Furnishing",df["Furnishing"].unique())
        Parking_Spaces = st.number_input("Parking Space ",min_value=int(df["Parking_Spaces"].min()),max_value=int(df["Parking_Spaces"].max()))
        
        
    Submit = st.form_submit_button("Predict", width=1800)   


#Predict
if Submit:

    new_data = pd.DataFrame([[
        Location,
        property,
        BHK,
        Bathrooms,
        Area_SqFt,
        Floor_No,
        Property_Age_Years,
        Furnishing,
        Parking_Spaces,
        Lift,
        Security
    ]],columns=features)

    # Encoder
    for i , j in Encoder.items():
        new_data[i] = j.transform(new_data[i])

    Price = model.predict(new_data)[0]

    st.success(f"Predict Price {Price:,.0f}")
