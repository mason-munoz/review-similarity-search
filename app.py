"""
Streamlit app for searching similar reviews.
Run embed_reviews.py first to build the vector store.
Then: streamlit run app.py
"""

import os
import streamlit as st
from openai import OpenAI
import chromadb
from dotenv import load_dotenv


load_dotenv()
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# Load the persisted ChromaDB
@st.cache_resource
def load_collection():
    chroma_client = chromadb.PersistentClient(path="./chroma_db")
    return chroma_client.get_collection("reviews")

collection = load_collection()

def create_embedding(text):
    """Embed a single text using OpenAI's text-embedding-3-small."""
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=[text]
    )
    return response.data[0].embedding

def find_similar(query_text, n=5):
    """Find the n most similar reviews to a given text."""
    query_embedding = create_embedding(query_text)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n
    )
    return results["documents"][0], results["distances"][0]

#--- App ----
st.title("Review Similarity Search")
st.caption(f"Search across {collection.count():,} customer reviews")

tab1, tab2 = st.tabs(["Search by Review", "Search by Topic"])

with tab1:
    query = st.text_area(
        "Enter a review and find similar ones:",
        placeholder="e.g. Absolutely wonderful - silky and sexy and comfortable"
    )
    n_results = st.slider("Number of results", min_value=1, max_value=10, value=5)

    if st.button("Search", key="review_search") and query:
        docs, distances = find_similar(query, n=n_results)
        st.subheader("Most similar reviews:")
        for i, (doc, dist) in enumerate(zip(docs, distances)):
            similarity = 1 - dist  # cosine distance -> similarity
            st.markdown(f"**{i+1}.** (Similarity: {similarity:.3f})")
            st.write(doc)
            st.divider()


with tab2:
    topics = ["quality", "fit", "style", "comfort", "price", "shipping"]
    selected_topic = st.selectbox("Pick a topic:", topics)
    custom_topic = st.text_input("...or type your own:")
    topic = custom_topic if custom_topic else selected_topic

    if st.button("Find reviews", key="topic_search"):
        docs, distances = find_similar(topic, n=5)
        st.subheader(f'Reviews related to "{topic}":')
        for i, (doc, dist) in enumerate(zip(docs, distances)):
            similarity = 1 - dist
            st.markdown(f"**{i+1}.** (Similarity: {similarity:.3f})")
            st.write(doc)
            st.divider()
