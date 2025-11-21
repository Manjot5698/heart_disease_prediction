import pandas as pd
import streamlit as st
import os 

# Title
st.title("Streamlit Elements Demo")
# Dataframe section
st.subheader("Dataframe")
df = pd.DataFrame({'Name':['Alice','Bob','Charlie','David'],
                   'Age':[25,32,37,45],
                   'Occupation':['Engineer','Doctor','Artist','Lawyer']})
st.dataframe(df)
## Data editor section (Editable dataframe)
st.divider()
st.subheader("Data Editor")
editable_df = st.data_editor(df)
st.divider()
# static table section
st.subheader("Static table")
st.table(df)
st.divider()

# Metrics section
st.subheader("Metrics")
st.metric(label ="Total Rows",value =len(df))
st.metric(label ="Average Age",value =round(df['Age'].mean(),1))
st.divider()

