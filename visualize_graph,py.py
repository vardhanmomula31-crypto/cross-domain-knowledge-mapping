import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# ----------------------------------------------------
# Load dataset
# ----------------------------------------------------
df = pd.read_csv(r"C:\Users\91984\Downloads\fake_news_dataset.csv")
df = df.fillna("Unknown")

# ----------------------------------------------------
# Build a cleaner graph using only first 20 rows
# ----------------------------------------------------
G = nx.DiGraph()

df_sample = df.head(20)

for idx, row in df_sample.iterrows():
    title = str(row["title"])
    author = str(row["author"])
    source = str(row["source"])
    category = str(row["category"])
    label = str(row["label"])

    G.add_edge(title, author, relation="written_by")
    G.add_edge(title, source, relation="published_by")
    G.add_edge(title, category, relation="category")
    G.add_edge(title, label, relation="label")

# ----------------------------------------------------
# Color coding
# ----------------------------------------------------
color_map = []
for node in G.nodes():
    if node in df_sample["title"].values:
        color_map.append("skyblue")      # Titles
    elif node in df_sample["author"].values:
        color_map.append("lightgreen")   # Authors
    elif node in df_sample["source"].values:
        color_map.append("orange")       # Sources
    elif node in df_sample["category"].values:
        color_map.append("violet")       # Categories
    elif node in df_sample["label"].values:
        color_map.append("red")          # Fake/Real
    else:
        color_map.append("gray")

# ----------------------------------------------------
# Draw graph (clean layout)
# ----------------------------------------------------
plt.figure(figsize=(26, 18))
pos = nx.spring_layout(G, k=1.2, iterations=200)

nx.draw(
    G,
    pos,
    with_labels=True,
    node_color=color_map,
    node_size=1200,
    font_size=7,
    arrows=True,
    alpha=0.9
)

plt.title("Clean Knowledge Graph from Fake News Dataset (Metadata-based)", fontsize=16)
plt.show()
