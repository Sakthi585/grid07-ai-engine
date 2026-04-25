# phase1_router.py
# using chromadb + ollama embeddings to match posts to bots by cosine similarity
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from personas import personas


# load the embedding model (need ollama running with nomic-embed-text pulled)
embedder = OllamaEmbeddings(model="nomic-embed-text")

# build the vector store from persona descriptions
# using cosine space so scores come back as 0-1
texts = [p["description"] for p in personas.values()]
ids   = [{"id": k} for k in personas.keys()]

store = Chroma.from_texts(
    texts=texts,
    metadatas=ids,
    embedding=embedder,
    collection_metadata={"hnsw:space": "cosine"},
)


def route_post_to_bots(post_content: str, threshold: float = 0.30):
    # get similarity scores for all 3 bots
    results = store.similarity_search_with_relevance_scores(post_content, k=3)

    matched = []
    print("\n--- similarity scores ---")
    for doc, score in results:
        bot = doc.metadata["id"]
        tag = "MATCHED" if score >= threshold else "skipped"
        print(f"  {bot}  score={score:.4f}  {tag}")
        if score >= threshold:
            matched.append(bot)
    print()

    return matched