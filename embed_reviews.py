"""
Run this once to embed all reviews and store them in ChromaDB.
Takes a few minutes and costs ~$0.02 in OpenAI API calls.
After this, the Streamlit app can query instantly without re-embedding.
"""
import os
import time
import glob
import pandas as pd
from openai import OpenAI
import chromadb
import kagglehub
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

# Download dataset from Kaggle if needed
dataset_path = kagglehub.dataset_download("nicapotato/womens-ecommerce-clothing-reviews")
csv_file = glob.glob(os.path.join(dataset_path, "*.csv"))[0]
print(f"Using dataset: {csv_file}")

# Load and clean the dataset
reviews = pd.read_csv(csv_file)
reviews = reviews.dropna(subset=['Review Text'])
all_texts = reviews["Review Text"].tolist()
print(f"Loaded {len(all_texts)} reviews")

# Embed in batches to avoid rate limits
def create_embeddings(text_list, chunk_size=1000):
    """Embed a list of texts using OpenAI's text-embedding-3-small, batched to avoid rate limits."""
    all_embeddings = []
    for i in range(0, len(text_list), chunk_size):
        print(f'Embedding reviews {i} to {i + chunk_size}')
        batch = text_list[i : i + chunk_size]

        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=batch
        )
        batch_embeddings = [record.embedding for record in response.data]
        all_embeddings.extend(batch_embeddings)
        time.sleep(1)
    return all_embeddings

print("Embedding reviews...")
embeddings = create_embeddings(all_texts)
print(f"Done! {len(embeddings)} vectors of dimension {len(embeddings[0])}")


# Store in ChromaDB (persisted to disk)
chroma_client = chromadb.PersistentClient(path="./chroma_db")
# wipe if re-running
try:
    chroma_client.delete_collection("reviews")
except:
    pass

collection = chroma_client.create_collection(
    name="reviews",
    metadata={"hnsw:space": "cosine"}
)


for i in range(0, len(all_texts), 5000):
    collection.add(
        embeddings=embeddings[i : i + 5000],
        documents=all_texts[i : i + 5000],
        ids=[str(j) for j in range(i, min(i + 5000, len(all_texts)))]
    )
    print(f"Added batch {i} to {min(i + 5000, len(all_texts))}")
print(f"Stored {collection.count()} reviews in ChromaDB (./chroma_db)")
print("You can now run the app: streamlit run app.py")
