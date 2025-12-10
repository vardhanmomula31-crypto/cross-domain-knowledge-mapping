# semantic_connection_finder.py

from sentence_transformers import SentenceTransformer, util

# Step 1: Define your sentences (relations written in natural language)
sentences = [
    "Albert Einstein developed the theory of relativity.",
    "Isaac Newton discovered the law of gravity.",
    "Marie Curie discovered radium and polonium.",
    "Charles Darwin proposed the theory of evolution.",
    "Elon Musk founded SpaceX in 2002.",
    "Jeff Bezos founded Amazon as an online bookstore.",
    "Bill Gates founded Microsoft with Paul Allen.",
    "Mark Zuckerberg created Facebook while studying at Harvard.",
    "Nikola Tesla invented the alternating current motor.",
    "Wright brothers invented the airplane."
]

# Step 2: Load the sentence transformer model
model = SentenceTransformer('all-MiniLM-L6-v2')

# Step 3: Encode all the sentences
embeddings = model.encode(sentences, convert_to_tensor=True)

# Step 4: Take user query input
query = input("Enter your query: ")

# Step 5: Encode the query
query_emb = model.encode(query, convert_to_tensor=True)

# Step 6: Compute cosine similarity between query and all sentences
cosine_scores = util.cos_sim(query_emb, embeddings)

# Step 7: Print similarity scores
print("\n--- Similarity Scores ---")
for i, sentence in enumerate(sentences):
    print(f"Similarity between query and '{sentence}' = {cosine_scores[0][i]:.4f}")

# Step 8: Find the top 3 most similar sentences
top_results = cosine_scores[0].topk(3)

print("\n--- Top 3 Most Similar Sentences ---")
for idx in top_results[1]:
    print(sentences[idx])

# Step 9: Reflection prompt (optional)
print("\nReflection:")
print("Try different queries like 'Who founded a company?' or 'Scientific discoveries'.")
print("Notice which queries match best and where the model might confuse meanings.")
