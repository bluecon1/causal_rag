import networkx as nx
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

def extract_edges(graph, df_columns):
    edges = []
    for (i, j) in graph.edges():
        edges.append(f"{df_columns[i]} → {df_columns[j]}")
    return edges

class GraphIndexer:
    def __init__(self, model_name="sentence-transformers/all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(model_name)
        self.index = None
        self.texts = []

    def build_index(self, texts):
        self.texts = texts
        embeddings = self.model.encode(texts)
        d = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(d)
        self.index.add(np.array(embeddings).astype('float32'))

    def query(self, q, k=5):
        q_embed = self.model.encode([q])
        D, I = self.index.search(q_embed.astype('float32'), k)
        return [self.texts[i] for i in I[0]]