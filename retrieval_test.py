from pdf_loader import load_pdf
from chunker import chunk_documents
from embedder import get_embedding_model
from vector_store import load_vector_store
import config

def retrieve(query, top_k):
    model=get_embedding_model()
    vector=model.embed_query(query)
    
    results=load_vector_store(model).similarity_search_with_score(query,top_k)
    
    
    retrieved_doc=[]
    if results and results[0]:
        
        for i in range(top_k):
            doc, score = results[i]
            rank=i+1
            content=doc.page_content
            page_num=doc.metadata.get("page")
            source=doc.metadata.get("source")
            retrieved_doc.append({"rank":rank,"page_num":page_num,"content":content,"source":source,"score":float(score)})
    return retrieved_doc
if __name__ =="__main__":
    with open("eval/questions.txt", "r",encoding="utf-8") as f:
        queries=f.readlines()
        f.close()
    for query in queries:
        print("Query: ",query)
        print(retrieve(query,config.k))
        print("\n")
