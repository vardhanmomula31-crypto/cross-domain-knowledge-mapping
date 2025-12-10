from sentence_transformers import SentenceTransformer, util

# 1️⃣ Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# 2️⃣ Example sentences
sentences = [
    "Artificial Intelligence connects multiple disciplines.",
    "Machine Learning is a branch of AI.",
    "The theory of relativity revolutionized physics.",
    "Elon Musk founded SpaceX to explore space."
]

# 3️⃣ Encode the sentences
embeddings = model.encode(sentences, convert_to_tensor=True)

# 4️⃣ Example query
query = "What is related to AI?"
query_emb = model.encode(query, convert_to_tensor=True)

# 5️⃣ Compute cosine similarity
cosine_scores = util.cos_sim(query_emb, embeddings)

# 6️⃣ Print similarity for each sentence
for i, sentence in enumerate(sentences):
    print(f"Similarity between query and '{sentence}' is {cosine_scores[0][i]:.4f}")

# 7️⃣ 👉 Find the most similar sentence (this part you asked about)
best_match_idx = cosine_scores[0].argmax()
print("\nMost similar sentence:")
print(sentences[best_match_idx])