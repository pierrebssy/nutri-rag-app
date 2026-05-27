"""
app.py — Interface Chainlit pour HuggingFace Spaces
Déploiement gratuit : https://huggingface.co/spaces
"""

import os
import chainlit as cl
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferWindowMemory
from langchain.prompts import PromptTemplate

# ── Configuration ──────────────────────────────────────────────────────────
GITHUB_TOKEN    = os.environ["GITHUB_TOKEN"]        # Secret HF Spaces
LLAMA_API_KEY   = os.environ["LLAMA_CLOUD_API_KEY"] # Secret HF Spaces
GITHUB_API_BASE = "https://models.inference.ai.azure.com"
LLM_MODEL       = "gpt-4o-mini"     # gpt-4o-mini = plus rapide et gratuit
EMBED_MODEL     = "text-embedding-3-small"
DB_DIR          = "./chroma_db"     # Dossier uploadé avec l'app

QA_PROMPT = PromptTemplate(
    input_variables=["context", "question", "chat_history"],
    template="""
Tu es un assistant expert qui répond aux questions en te basant UNIQUEMENT sur les documents fournis.
Si la réponse ne se trouve pas dans les documents, dis-le clairement.
Cite toujours la source du document (nom du fichier) dans ta réponse.
Réponds en français sauf si on te demande autrement.
Sois précis, structuré et clair.

Historique :
{chat_history}

Contexte des documents :
{context}

Question : {question}

Réponse :
""",
)


def build_chain():
    """Construit la chaîne RAG au démarrage."""
    embeddings = OpenAIEmbeddings(
        model=EMBED_MODEL,
        openai_api_key=GITHUB_TOKEN,
        openai_api_base=GITHUB_API_BASE,
    )
    vectordb = Chroma(
        persist_directory=DB_DIR,
        embedding_function=embeddings,
    )
    llm = ChatOpenAI(
        model=LLM_MODEL,
        openai_api_key=GITHUB_TOKEN,
        openai_api_base=GITHUB_API_BASE,
        temperature=0.1,
        streaming=True,   # Réponse en streaming (mot par mot)
    )
    memory = ConversationBufferWindowMemory(
        memory_key="chat_history",
        return_messages=True,
        output_key="answer",
        k=5,
    )
    chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectordb.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 5, "fetch_k": 20},
        ),
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": QA_PROMPT},
    )
    return chain


# ── Chainlit hooks ─────────────────────────────────────────────────────────

@cl.on_chat_start
async def on_chat_start():
    """Initialisation à chaque nouvelle conversation."""
    chain = build_chain()
    cl.user_session.set("chain", chain)

    await cl.Message(
        content=(
            "👋 Bonjour ! Je suis ton assistant documentaire.\n\n"
            "📚 J'ai accès à ta base de documents PDF. "
            "Pose-moi n'importe quelle question !"
        )
    ).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Traitement de chaque message utilisateur."""
    chain = cl.user_session.get("chain")

    # Message "en train de répondre..."
    response_msg = cl.Message(content="")
    await response_msg.send()

    # Appel de la chaîne RAG
    result = await cl.make_async(chain)({"question": message.content})

    answer = result["answer"]
    source_docs = result.get("source_documents", [])

    # Affiche la réponse
    response_msg.content = answer

    # Ajoute les sources en bas du message
    if source_docs:
        sources = list({
            doc.metadata.get("source", "document inconnu")
            for doc in source_docs
        })
        sources_text = "\n\n---\n📚 **Sources :** " + " · ".join(f"`{s}`" for s in sources)
        response_msg.content += sources_text

    await response_msg.update()
