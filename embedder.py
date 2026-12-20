from sentence_transformers import SentenceTransformer
from langchain_huggingface import HuggingFaceEmbeddings
import config

def get_embedding_model():

    return HuggingFaceEmbeddings(model_name=config.embedding)

if __name__=="__main__":
    model = get_embedding_model()
    vector = model.embed_query("What is full form of AI")
    print("Vector length: ", len(vector))
    print(vector[:5])