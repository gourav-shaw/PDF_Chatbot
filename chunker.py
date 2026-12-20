from langchain_text_splitters import RecursiveCharacterTextSplitter 
from pdf_loader import load_pdf
import config
def chunk_documents(documents,chunk_size,chunk_overlap):
    text_splitter=RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunked_docs=text_splitter.split_documents(documents)
    total_chunks=len(chunked_docs)
    return chunked_docs,total_chunks
if __name__== "__main__":
    docs=load_pdf("data")
    chunks,total_chunks=chunk_documents(docs,config.chunk_size,config.chunk_overlap)
    max_len = 0
    empty_chunks = 0
    for chunk in chunks:
        text = chunk.page_content
        if len(text) > max_len:
            max_len = len(text)
        if not text.strip():
            empty_chunks += 1
    print("Max chunk length: ", max_len)
    print("Empty chunks: ", empty_chunks)
    print("Total Chunks: ",total_chunks)
    print(chunks[0].metadata)