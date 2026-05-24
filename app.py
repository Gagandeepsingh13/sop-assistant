import os
import chainlit as cl
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# ── Ollama host ────────────────────────────────────────────
# Locally:      defaults to http://localhost:11434
# Kubernetes:   reads OLLAMA_HOST = http://ollama-service:11434
# Docker Compose: reads OLLAMA_HOST = http://ollama:11434
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
print(f"Connecting to Ollama at: {OLLAMA_HOST}")

# ── Load vector store ──────────────────────────────────────
embeddings = OllamaEmbeddings(
    model="nomic-embed-text",
    base_url=OLLAMA_HOST
)

vectordb = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embeddings
)

retriever = vectordb.as_retriever(search_kwargs={"k": 4})

# ── Load LLM ───────────────────────────────────────────────
llm = ChatOllama(
    model="llama3.2:1b",
    temperature=0,
    base_url=OLLAMA_HOST,
    num_ctx=2048
)

# ── Prompt template ────────────────────────────────────────
prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are an SOP knowledge assistant.
Answer ONLY using the SOP content provided below.
If the answer is not found in the content, say:
"I could not find this information in the SOP documents."

SOP Content:
{context}

Question: {question}
Answer:"""
)

# ── Format retrieved docs ──────────────────────────────────
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# ── Welcome message ────────────────────────────────────────
@cl.on_chat_start
async def start():
    await cl.Message(
        content="Hello! I am your SOP Knowledge Assistant. Ask me anything about your company procedures."
    ).send()

# ── Message handler ────────────────────────────────────────
@cl.on_message
async def handle(message: cl.Message):
    try:
        question = message.content

        rag_chain = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | llm
            | StrOutputParser()
        )

        msg = cl.Message(content="")
        await msg.send()

        async for chunk in rag_chain.astream(question):
            await msg.stream_token(chunk)

        # Add source citations
        docs = retriever.invoke(question)
        sources = set()
        for d in docs:
            source = d.metadata.get("source")
            if source:
                filename = source.replace("\\", "/").split("/")[-1]
                sources.add(filename)

        if sources:
            await msg.stream_token(
                "\n\n**Sources:**\n" + "\n".join(f"- {s}" for s in sources)
            )

        await msg.update()

    except Exception as e:
        await cl.Message(content=f"Error: {str(e)}").send()
