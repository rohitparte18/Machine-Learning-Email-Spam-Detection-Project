import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(page_title="SpamGuard AI", page_icon="🛡️", layout="centered")

@st.cache_resource
def load_and_train():
    data = pd.read_csv("spam.csv", encoding='latin-1')
    data = data[['v1','v2']]
    data.columns = ['label','message']
    
    initial_shape = data.shape[0]
    data = data.drop_duplicates(keep='first')
    cleaned_shape = data.shape[0]
    duplicates_removed = initial_shape - cleaned_shape
    
    data['label_num'] = data['label'].map({'ham': 0, 'spam': 1})

    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(data['message'])
    y = data['label_num']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = MultinomialNB()
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    
    return data, model, vectorizer, y_test, y_pred, duplicates_removed

data, model, vectorizer, y_test, y_pred, duplicates_removed = load_and_train()

st.title("🛡️ SpamGuard AI")
st.caption("A Machine Learning Micro-Project powered by Naive Bayes")
st.divider()

tab1, tab2, tab3 = st.tabs(["🔍 Detect Spam", "📊 Model Analytics", "📁 Dataset Explorer"])

with tab1:
    st.subheader("Analyze a Message")
    user_input = st.text_area("Paste an SMS or Email below:", height=120, placeholder="Congratulations! You've won a $1,000 gift card. Click here to claim...")
    
    if st.button("Run Analysis", type="primary", use_container_width=True):
        if user_input.strip() == "":
            st.warning("Please enter some text to analyze.")
        else:
            vectorized_text = vectorizer.transform([user_input])
            
            prediction = model.predict(vectorized_text)[0]
            probabilities = model.predict_proba(vectorized_text)[0]
            
            spam_prob = probabilities[1] * 100
            ham_prob = probabilities[0] * 100
            
            st.write("### Result:")
            
            if prediction == 1:
                st.error("🚨 **THREAT DETECTED: SPAM**")
                st.progress(int(spam_prob))
                st.write(f"**Confidence Score:** {spam_prob:.2f}% Spam")
            else:
                st.success("✅ **SAFE: NORMAL MESSAGE (HAM)**")
                st.progress(int(ham_prob))
                st.write(f"**Confidence Score:** {ham_prob:.2f}% Safe")
            
            with st.expander("Show Machine Learning Breakdown"):
                st.write("Here is how the model processed your message:")
                words_recognized = vectorized_text.nnz 
                st.write(f"- **Vocabulary matched:** {words_recognized} words known to the model.")
                st.write("- **Algorithm used:** Multinomial Naive Bayes")

with tab2:
    st.subheader("Model Performance")
    
    col1, col2 = st.columns(2)
    with col1:
        acc = accuracy_score(y_test, y_pred)
        st.metric(label="Testing Accuracy", value=f"{acc * 100:.2f}%", delta="High Reliability")
    with col2:
        st.metric(label="Total Test Samples", value=len(y_test))
        
    st.write("#### Confusion Matrix")
    st.info("This matrix shows where the model made correct predictions vs. mistakes (False Positives/Negatives).")
    cm = confusion_matrix(y_test, y_pred)
    st.dataframe(pd.DataFrame(cm, columns=["Predicted Ham", "Predicted Spam"], index=["Actual Ham", "Actual Spam"]), use_container_width=True)

with tab3:
    st.subheader("Dataset Insights")
    st.write("To improve model accuracy, the raw dataset was preprocessed before training.")
    
    st.success(f"🧹 **Data Cleaning:** {duplicates_removed} duplicate rows were successfully removed from the original dataset.")
    
    col1, col2 = st.columns(2)
    with col1:
        st.write("**Current Data Distribution:**")
        st.bar_chart(data['label'].value_counts(), color="#ff4b4b")
    with col2:
        st.write("**Dataset Sample:**")
        st.write(f"Total Rows: {data.shape[0]}")
        st.write(f"Total Columns: {data.shape[1]}")
        
    st.write("**Raw Data Preview:**")
    st.dataframe(data.head(10), use_container_width=True)