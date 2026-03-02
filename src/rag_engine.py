class RagEngine:
    def __init__(self, indexer, llm_client):
        self.indexer = indexer
        self.llm = llm_client

    def ask(self, query):
        retrieved = self.indexer.query(query)

        # Look for gaps (simple heuristic: if nothing retrieved)
        if len(retrieved) == 0:
            gap_msg = f"No causal edges found for query: {query}. Suggest hypotheses."
            llm_reply = self.llm.generate(gap_msg)
            return {"retrieved": [], "llm_gap_fill": llm_reply}

        else:
            context = "\n".join(retrieved)
            prompt = f"""
You are an AI analyzing causal graph relationships.
Here are the relevant edges:
{context}

The user asked: {query}

If the causal graph is insufficient, hypothesize missing pathways.
"""
            llm_reply = self.llm.generate(prompt)
            return {"retrieved": retrieved, "llm_gap_fill": llm_reply}