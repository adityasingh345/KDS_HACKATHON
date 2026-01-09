import faiss
import pickle
from sentence_transformers import SentenceTransformer

# safer file path handling better than os.path
from pathlib import Path

# indexing model and query model must be same 
model = SentenceTransformer("all-MiniLM-L6-v2")


# this function reconstructs everything saved during indexing 
def load_index(index_path):
    
    # restores-> vector space , distance metric , stored embeddings 
    index = faiss.read_index(str(index_path))
    
    # loading of stored chunks 
    with open(index_path.with_suffix(".index.chunks"), "rb") as f:
        chunks = pickle.load(f)
    return index, chunks



# this function's purpose -> claim/query , a specific book, number of results 
def retrieve_evidence(
    query: str,
    book_name: str,
    k: int = 5
):
    
    # locate the novel Index 
    novels_dir = Path("data/novels")

    index_path = novels_dir / f"{book_name}.index"

    # error handling 
    if not index_path.exists():
        raise FileNotFoundError(
            f"Index not found for '{book_name}'. "
            f"Available books: {[p.stem for p in novels_dir.glob('*.index')]}"
        )

    # load index and chunks
    index, chunks = load_index(index_path)

    #query is wrapped in a list shape [1, 384]
    query_embedding = model.encode([query])
    
    # search FAISS index ignoring distance and keeping indices
    _, indices = index.search(query_embedding, k)

    # map index to actual text 
    # FAISS Index -> chunk ID -> original text 
    return [chunks[i] for i in indices[0]]


# test block
if __name__ == "__main__":
    claim = "The character avoids violence"
    book_name = "The Count of Monte Cristo"

    results = retrieve_evidence(claim, book_name)

    print(f"\n Retrieved evidence for claim: '{claim}'\n")

    for i, text in enumerate(results, 1):
        print(f"--- Evidence {i} ---")
        print(text[:400])
        
