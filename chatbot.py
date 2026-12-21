from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

import gradio as gr
import os
from dotenv import load_dotenv

# Load environment variables (for compatibility)
load_dotenv()

# Paths
PDF_PATH = r"D:\Users\Chatbot-with-RAG-and-LangChain-main\NIPS-2017-attention-is-all-you-need-Paper.pdf"
CHROMA_PATH = r"D:\Users\Chatbot-with-RAG-and-LangChain-main\chroma_db"

# Ensure PDF exists
if not os.path.exists(PDF_PATH):
    raise FileNotFoundError(f"PDF not found at: {PDF_PATH}")

# Load and split the PDF into text chunks
loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
docs = text_splitter.split_documents(documents)

# Create embeddings using Ollama (you can replace with another embedding model if available)
embeddings_model = OllamaEmbeddings(model="nomic-embed-text")

# Create or connect to Chroma vector store
vector_store = Chroma(
    collection_name="example_collection",
    embedding_function=embeddings_model,
    persist_directory=CHROMA_PATH,
)

# Add PDF data if not already stored
if len(vector_store.get()["ids"]) == 0:
    print("Adding PDF data to Chroma vector database...")
    vector_store.add_documents(docs)
    vector_store._client.persist()
    print("Data stored successfully!")

# Set up retriever
num_results = 5
retriever = vector_store.as_retriever(search_kwargs={"k": num_results})

# Initialize local Ollama model (you can replace "gemma" with "llama3" or "mistral")
llm = OllamaLLM(model="gemma", temperature=0.5)

# Chat response generator
def stream_response(message, history):
    docs = retriever.invoke(message)
    knowledge = ""

    for doc in docs:
        knowledge += doc.page_content + "\n\n"

    if message:
        partial_message = ""
        rag_prompt = f"""
        You are an assistant that answers questions only based on the given knowledge below.
        Do not use any external or internal knowledge.

        Question: {message}
        Conversation history: {history}

        The knowledge: {knowledge}
        """

        print("\nRAG prompt sent to model:\n", rag_prompt)

        for chunk in llm.stream(rag_prompt):
            partial_message += chunk
            yield partial_message

# Gradio Chat UI
chatbot = gr.ChatInterface(
    stream_response,
    textbox=gr.Textbox(
        placeholder="Ask a question about the PDF...",
        container=False,
        autoscroll=True,
        scale=7,
    ),
)

# Launch app
chatbot.launch()
