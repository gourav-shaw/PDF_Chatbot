import os
from langchain_community.document_loaders import PyPDFLoader

def load_pdf(path):
    num_pdfs=0
    all_docs=[]
    for filename in sorted(os.listdir(path)):
        if filename.lower().endswith(".pdf"):
            pdf_path=os.path.join(path,filename)
            loader=PyPDFLoader(pdf_path)
            doc=loader.load()
            all_docs.extend(doc)
            num_pdfs+=1
    print("Num of pdfs: ",num_pdfs)
    return all_docs

if __name__ == "__main__":
    pdf=load_pdf("data")
    total_chars = 0
    empty_pages = 0
    for doc in pdf:
        text = doc.page_content
        total_chars += len(text)
        if not text.strip():
            empty_pages += 1
    print("Total characters: ", total_chars)
    print("Empty pages: ", empty_pages)
    print(pdf[1].metadata)