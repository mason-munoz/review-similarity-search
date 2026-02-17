# review-similarity-search

Using text embeddings and vector search to find similar reviews in e-commerce customer feedback.

Given any review or topic, this app searches across ~23,000 customer reviews and returns the most similar ones using cosine similarity on OpenAI embeddings stored in ChromaDB.

## How It Works

1. **`embed_reviews.py`** — Embeds all reviews using OpenAI's `text-embedding-3-small` and stores them in a local ChromaDB vector database. Run this once.
2. **`app.py`** — Streamlit app that lets you type in a review or pick a topic and instantly find the most similar reviews.

## Quick Start

```bash
pip install -r requirements.txt

# add your API key to a .env file
echo 'OPENAI_API_KEY=your-key-here' > .env

# embed the reviews (one-time, takes a few minutes — dataset downloads automatically)
python embed_reviews.py

# launch the app
streamlit run app.py
```

## Demo

### Search by Review
Type in a review like *"This shirt is wonderful!"* and get back the closest matches:

![Review search demo](demo_review_search.png)

### Search by Topic
Pick a topic like "fit" or "quality" or type your own — the app finds reviews most relevant to that topic:

![Topic search demo](demo_topic_search.png)

## Dataset

[Women's Clothing E-Commerce Reviews](https://www.kaggle.com/datasets/nicapotato/womens-ecommerce-clothing-reviews) — ~23,000 reviews from the `Review Text` column. Downloaded automatically via `kagglehub` when you run `embed_reviews.py`.

## Tools

- OpenAI Embeddings API (`text-embedding-3-small`)
- ChromaDB for persistent vector storage and similarity search
- Streamlit for the interface
