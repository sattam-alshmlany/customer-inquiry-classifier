import streamlit as st

from classifier import classify_by_keywords, load_data, predict, train
from replies import REPLIES

# Below this confidence the app does not guess: a person should read the message.
MIN_CONFIDENCE = 0.45


@st.cache_resource
def get_model():
    return train(load_data())


st.set_page_config(page_title="Customer Inquiry Classifier", page_icon="💬")
st.markdown(
    "<style>.stMarkdown, .stAlert, textarea, label {direction: rtl; text-align: right;}</style>",
    unsafe_allow_html=True,
)
st.title("مصنف استفسارات العملاء")
st.write("اكتب استفسار العميل، والأداة تحدد نوعه وتقترح رد يراجعه الموظف.")

message = st.text_area("استفسار العميل", placeholder="مثال: ما يفتح معي الحساب من أمس")

if st.button("صنّف"):
    if not message.strip():
        st.warning("اكتب الاستفسار أول.")
    else:
        label, confidence = predict(get_model(), message)
        if confidence < MIN_CONFIDENCE:
            st.warning(f"غير متأكد ({confidence:.0%}). حوّله لموظف. أقرب تصنيف: {label}")
        else:
            st.success(f"التصنيف: {label} ({confidence:.0%})")
            st.text_area("الرد المقترح", REPLIES[label], height=120)
        st.caption(f"للمقارنة، طريقة الكلمات تقول: {classify_by_keywords(message)}")
