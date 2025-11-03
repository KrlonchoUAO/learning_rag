# app.py
import os
import time
import bs4
import streamlit as st
from dotenv import load_dotenv

from langchain.tools import tool
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.agents import create_agent

# =============== Config inicial ===============
load_dotenv()
os.environ.setdefault("USER_AGENT", "LEARNING_RAG/0.1 (contact: you@example.com)")
st.set_page_config(page_title="RAG + Ollama", page_icon="💬", layout="wide")

# =============== Sidebar: Modelo y parámetros ===============
st.sidebar.header("⚙️ Configuración")

# Incluyo variantes q4 para laptops con 6 GB VRAM
MODEL_OPTIONS = [
    "llama3.1:8b-instruct-q4_K_M",
    "llama3.1:8b",
    "qwen3:14b-q4_K_M",
    "qwen3:14b",
    "SimonPu/gpt-oss:20b_Q4_K_M",
    "gpt-oss:20b",
]
model_name = st.sidebar.selectbox("Modelo Ollama", MODEL_OPTIONS, index=0)

temperature = st.sidebar.slider("temperature", 0.0, 2.0, 0.7, 0.1)
top_p = st.sidebar.slider("top_p", 0.0, 1.0, 0.95, 0.05)
top_k = st.sidebar.slider("top_k", 1, 100, 40, 1)
max_tokens = st.sidebar.slider("max_tokens (num_predict)", 64, 4096, 512, 64)
repeat_penalty = st.sidebar.slider("repeat_penalty", 0.8, 1.2, 1.0, 0.01)
keep_alive_minutes = st.sidebar.select_slider("Mantener en RAM (keep_alive)", options=[1,2,5,10,30], value=5)

st.sidebar.caption(
    "Embeddings: `nomic-embed-text:latest` · VectorDB: Chroma persistente `./chroma_db_ollama`"
)

# =============== Construcción / carga del índice ===============
@st.cache_resource(show_spinner=True)
def build_vector_store():
    bs4_strainer = bs4.SoupStrainer(class_=("post-title", "post-header", "post-content"))
    loader = WebBaseLoader(
        web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
        bs_kwargs={"parse_only": bs4_strainer},
    )
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150,
        add_start_index=True,
    )
    splits = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")

    persist_dir = "./chroma_db_ollama"
    vector_store = Chroma(
        collection_name="example_collection_ollama",
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )

    # indexar si está vacío
    if not vector_store._collection.count():
        vector_store.add_documents(splits)

    return vector_store

vector_store = build_vector_store()

# =============== Herramienta RAG ===============
@tool(response_format="content_and_artifact")
def retrieve_context(query: str):
    """Retrieve information to help answer a query."""
    retrieved_docs = vector_store.similarity_search(query, k=3)
    serialized = "\n\n".join(
        (f"Source: {doc.metadata}\nContent: {doc.page_content}") for doc in retrieved_docs
    )
    return serialized, retrieved_docs

tools = [retrieve_context]
SYSTEM_PROMPT = (
    "You are a helpful assistant. Use the `retrieve_context` tool to fetch "
    "relevant passages from a blog post about AI agents when useful. Keep answers concise; cite short snippets."
)

def make_llm():
    """Configura ChatOllama con parámetros del sidebar y modelo en memoria (keep_alive)."""
    return ChatOllama(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        num_predict=max_tokens,
        repeat_penalty=repeat_penalty,
        keep_alive=f"{keep_alive_minutes}m",  # <-- mantener el modelo cargado
    )

def make_agent():
    return create_agent(make_llm(), tools, system_prompt=SYSTEM_PROMPT)

# =============== Estado de conversación y métricas ===============
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "¡Hola! Soy tu asistente con RAG. Pregúntame lo que quieras 😊"}
    ]
if "timings" not in st.session_state:
    # dict: {model_name: [t1, t2, ...]}
    st.session_state.timings = {}

st.title("💬 RAG + Ollama (LangChain + Streamlit)")
st.caption("Chat con recuperación de contexto y métricas por modelo.")

# Muestra historial
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Panel de métricas (sidebar)
st.sidebar.subheader("📈 Rendimiento acumulado")
if st.session_state.timings:
    import pandas as pd
    avg = {m: sum(v)/len(v) for m, v in st.session_state.timings.items() if v}
    df = pd.DataFrame(
        [{"Modelo": m, "Promedio (s)": round(t, 2)} for m, t in sorted(avg.items(), key=lambda x: x[1])]
    )
    st.sidebar.dataframe(df, use_container_width=True, hide_index=True)
    st.sidebar.bar_chart(df.set_index("Modelo"))
else:
    st.sidebar.info("Aún no hay mediciones.")

# =============== Input de chat ===============
user_input = st.chat_input("Escribe tu pregunta...")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    agent = make_agent()

    # Medición de tiempo
    start = time.perf_counter()
    try:
        result = agent.invoke({"messages": [{"role": "user", "content": user_input}]})
        elapsed = time.perf_counter() - start
        answer = result["messages"][-1].content if "messages" in result else str(result)

        with st.chat_message("assistant"):
            st.markdown(answer)
            st.caption(f"⏱️ {elapsed:.2f} s · Modelo: `{model_name}` · keep_alive={keep_alive_minutes}m")

        st.session_state.messages.append(
            {"role": "assistant", "content": f"{answer}\n\n*⏱️ {elapsed:.2f}s · {model_name}*"}
        )

        st.session_state.timings.setdefault(model_name, []).append(elapsed)

    except Exception as e:
        elapsed = time.perf_counter() - start
        err = f"⚠️ Error: `{e}` (tardó {elapsed:.2f}s)"
        with st.chat_message("assistant"):
            st.error(err)
        st.session_state.messages.append({"role": "assistant", "content": err})

# =============== Controles ===============
c1, c2, c3 = st.columns(3)
with c1:
    if st.button("🧹 Limpiar chat"):
        st.session_state.messages = [
            {"role": "assistant", "content": "Chat reiniciado. ¿Sobre qué quieres hablar ahora?"}
        ]
        st.rerun()
with c2:
    if st.button("🔁 Reindexar (forzar)"):
        import shutil
        persist_dir = "./chroma_db_ollama"
        try:
            if os.path.exists(persist_dir):
                shutil.rmtree(persist_dir)
            build_vector_store.clear()
            _ = build_vector_store()
            st.success("Índice reconstruido.")
        except Exception as e:
            st.error(f"Error reindexando: {e}")
with c3:
    if st.button("📊 Resetear métricas"):
        st.session_state.timings = {}
        st.success("Métricas borradas.")
