import os

def chunk_novel(text, chunk_size = 1000, overlap = 300):
    chunks = []
    start = 0 
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks 

if __name__ == "__main__":
    novels_path = 'data/novels'
    
    all_books_chunks = {}
    
    for filename in os.listdir(novels_path):
        if filename.endswith(".txt"):
            book_path = os.path.join(novels_path, filename)
            
            with open(book_path, "r", encoding="utf-8") as f:
                text = f.read()
            
            chunks = chunk_novel(text)
            book_id = filename.replace(".txt", "")
            all_books_chunks[book_id] = chunks 
            
            print(f"\n📘 Book: {book_id}")
            print(f"Total chunks: {len(chunks)}")
            print("Sample chunk:")
            
    print("finished")