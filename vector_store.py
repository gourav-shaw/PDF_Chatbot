from pdf_loader import load_pdf
from chunker import chunk_documents
from embedder import get_embedding_model
import config
from langchain_community.vectorstores import FAISS

def build_vector_store(chunks, embedding_model):
    return FAISS.from_documents(chunks, embedding_model)

def save_vector_store(vector_store):
    vector_store.save_local(config.index_path)

def load_vector_store(embedding_model):
    return FAISS.load_local(config.index_path, embedding_model,allow_dangerous_deserialization=True)

if __name__=="__main__":
    docs=load_pdf("data")
    chunks,total_chunks=chunk_documents(docs,config.chunk_size,config.chunk_overlap)
    model=get_embedding_model()
    vector_store =build_vector_store(chunks,model)
    print(vector_store.index.ntotal)

    save_vector_store(vector_store )
    loaded_store=load_vector_store(model)
    print(loaded_store.index.ntotal)