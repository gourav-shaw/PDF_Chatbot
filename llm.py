from langchain_ollama import ChatOllama
import config
model=ChatOllama(
    model=config.llm_model,
    temperature=config.temperature,
    base_url=config.ollama_base_url
)
print(model.invoke("What is AI?").content)
