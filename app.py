"""Minimal web UI: streamlit run app.py"""
import streamlit as st
import rag

st.title("Nepal Labour & Consumer Law Q&A")
st.caption("Personal demo over the Labour Act 2017 (original text) and Consumer Protection Act 2018. Not legal advice.")
q = st.text_input("Ask a question")
if q:
    with st.spinner("Searching the Acts..."):
        answer, hits = rag.ask(q)
    st.markdown(answer)
    with st.expander("Retrieved sections"):
        for h in hits:
            st.markdown(f"**{h['act']}, Section {h['section']}: {h['title']}** (page {h['page']}, distance {h['distance']:.3f})")
            st.text(h["text"][:1500])
