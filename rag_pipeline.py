from retrieval_test import retrieve
from langchain_ollama import ChatOllama
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
import config

def format_docs(retrieved_doc):
    parts = []
    for doc in retrieved_doc:
        source = doc["source"]
        page = doc["page_num"] + 1
        parts.append(f"[Source: {source}, Page {page}]\n{doc['content']}")
    return "\n\n".join(parts)
def answer_question(question):
    retrieved = retrieve(question, 4)
    if not retrieved or retrieved[0]["score"] > config.score_threshold:
        return "I don't know based on the provided documents.", retrieved
    context = format_docs(retrieved)
    llm = ChatOllama(model=config.llm_model, temperature=config.temperature, base_url=config.ollama_base_url)
    prompt=ChatPromptTemplate.from_template("""Answer the query using ONLY the given context. If the answer is not in the context, say "I don't know based on the provided documents.Add citation in this way [Source: file_name, Page number] after every answer"
    Context: {context}
    Query: {question}""")
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context":{context}, "question": {question}})
    return answer, retrieved
if __name__ == "__main__":
    answer, sources = answer_question("Describe K-Means Clustering Briefly")
    print(answer)
    answer, sources = answer_question("What is Apple?")
    print(answer)