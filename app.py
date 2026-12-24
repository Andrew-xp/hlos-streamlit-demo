from pathlib import Path
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="HLOS | Teaching Lab", page_icon="🏥")
st.caption("HLOS   /   MACHINE LEARNING LAB     •     01")
st.title("Hospital Length of Stay")
st.write("تقدير مدة الإقامة بالأيام باستخدام بيانات Microsoft الاصطناعية.")
st.info("نموذج تعليمي فقط. استخدم حالات افتراضية ولا تعتمد عليه لاتخاذ قرارات طبية.")

@st.cache_resource
def load_model():
    # Load only the trusted model included in this project.
    return joblib.load(Path(__file__).with_name("model.joblib"))

model = load_model()
with st.form("admission"):
    a, b, c = st.columns(3)
    gender = a.selectbox("Gender · الجنس", ["F", "M"])
    count = b.selectbox("Readmissions · إعادة الدخول", ["0", "1", "2", "3", "4", "5+"],
                        help="عدد مرات إعادة الدخول خلال آخر 180 يومًا")
    facility = c.selectbox("Facility · المنشأة", list("ABCDE"))
    submit = st.form_submit_button("Predict LOS · احسب التقدير", type="primary")

if submit:
    row = pd.DataFrame([{"gender": gender, "rcount": count, "facid": facility}])
    days = model.predict(row)[0]
    st.metric("Estimated stay · مدة الإقامة", f"{days:.2f} days")
    st.caption(f"Gender {gender}   |   Readmissions {count}   |   Facility {facility}")
else:
    st.write("اختر القيم ثم اضغط على الزر لعرض التقدير.")

with st.expander("About this model · عن النموذج"):
    st.write("Decision Tree Regressor · One-Hot Encoding · 78,650 admissions")
    st.write("تدرّب النموذج على حالات انتهت قبل 20 أكتوبر 2012. الهدف من التطبيق هو تعلّم النشر.")
    st.link_button("Microsoft data dictionary", "https://microsoft.github.io/r-server-hospital-length-of-stay/input_data.html")
