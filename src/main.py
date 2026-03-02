from data_loader import load_data
from preprocess import preprocess
from causal_discovery import run_pc
from graph_indexer import extract_edges, GraphIndexer
from rag_engine import RagEngine

class DummyLLM:
    def generate(self, prompt):
        return "LLM reasoning: " + prompt[:200] + "..."

def main():
    # 1. Load
    df = load_data()

    # 2. Preprocess
    clean_df, encoders = preprocess(df)

    # 3. Causal discovery
    graph = run_pc(clean_df)

    # 4. Extract edges
    edges = extract_edges(graph, clean_df.columns.tolist())

    # 5. Build RAG index
    indexer = GraphIndexer()
    indexer.build_index(edges)

    rag = RagEngine(indexer, DummyLLM())

    # 6. Example user query
    query = "How does payment method influence price?"
    result = rag.ask(query)

    print(result)

if __name__ == "__main__":
    main()