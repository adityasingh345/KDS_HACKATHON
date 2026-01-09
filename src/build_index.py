# converts text into numerical vectors embeddings
from sentence_transformers import SentenceTransformer

#fast library for similarity search on vectors
import faiss

# saves python objects to disk
import pickle

#function that splits long texts into smaller chunks 
from chunk_novel import chunk_novel

# for file and directory handling 
import os 


# loads a pretrained sentence embeddign model
model = SentenceTransformer("all-MiniLM-L6-v2")


def build_index(chunks, index_path):
    embeddings = model.encode(chunks, show_progress_bar=True)
    dim = embeddings.shape[1]

    #Creates Faiss index Indexflat2-> brute force search uses l2 distance very accurate and simple no training needed
    index = faiss.IndexFlatL2(dim)
    # adding vectors to index
    index.add(embeddings)

    faiss.write_index(index, index_path)

    # FAISS stors only vectors, we need original text to return answers pickel-> cooresponding text chunks
    with open(index_path + ".chunks", "wb") as f:
        pickle.dump(chunks, f)


# main execution block Code only run when file is executed directly 
if __name__ == "__main__":
    novels_path = "data/novels"

    # loop through all.txt files 
    for filename in os.listdir(novels_path):
        if filename.endswith(".txt"):
            #extract book_id 
            book_id = filename.replace(".txt", "")
            book_path = os.path.join(novels_path, filename)

            print(f"\n📘 Processing {book_id}")

            # loads full book into memory 
            text = open(book_path, encoding="utf-8").read()
            # function
            chunks = chunk_novel(text)

            #build index for each book 
            index_path = f"data/novels/{book_id}.index"
            build_index(chunks, index_path)

            print(f"Index built for {book_id}")

    
# WORKFLOW
# novels.txt -> chunk text -> sentence embeddings -> faiss vector index -> saved for retrieval 
