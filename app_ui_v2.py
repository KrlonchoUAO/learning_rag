# app_streaming.py
import os
import time
import math
import bs4
import streamlit as st
from dotenv import load_dotenv

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ===================== Config base =====================
load_dotenv()
os.environ.setdefault("USER_AGENT", "LEARNING_RAG/0.1 (contact: you@example.com)")
st.set_page_config(page_title="RAG + Ollama (Streaming)", page_icon="💬", layout="wide")

# ===================== Sidebar =====================
st.sidebar.header("⚙️ Configuración")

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
keep_alive_minutes = st.sidebar.select_slider("Mantener en RAM (keep_alive)", options=[1, 2, 5, 10, 30], value=5)

st.sidebar.caption("Embeddings: `nomic-embed-text:latest` · VectorDB: Chroma `./chroma_db_ollama`")

# ===================== Indexado RAG =====================
@st.cache_resource(show_spinner=True)
def build_vector_store():
    # Carga del blog (filtrando título/headers/contenido)
    bs4_strainer = bs4.SoupStrainer(class_=("post-title", "post-header", "post-content"))
    loader = WebBaseLoader(
        web_paths=("https://lilianweng.github.io/posts/2023-06-23-agent/",),
        bs_kwargs={"parse_only": bs4_strainer},
    )
    docs = loader.load()

    splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150, add_start_index=True)
    splits = splitter.split_documents(docs)

    embeddings = OllamaEmbeddings(model="nomic-embed-text:latest")
    persist_dir = "./chroma_db_ollama"

    vs = Chroma(
        collection_name="example_collection_ollama",
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )

    if not vs._collection.count():
        vs.add_documents(splits)

    return vs

vector_store = build_vector_store()

def retrieve_context(query: str, k: int = 3):
    docs = vector_store.similarity_search(query, k=k)
    ctx = "\n\n".join([f"Source: {d.metadata}\nContent: {d.page_content}" for d in docs])
    return ctx, docs

# ===================== LLM con streaming =====================
def make_llm():
    return ChatOllama(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        num_predict=max_tokens,
        repeat_penalty=repeat_penalty,
        keep_alive=f"{keep_alive_minutes}m",  # <--- Mantiene el modelo en RAM
    )

SYSTEM_PROMPT = (
    "You are a helpful assistant. You will be given some retrieved context from a blog post "
    "about AI agents. Use it only if relevant, and keep answers concise. Add a short snippet "
    "from the context when it helps clarity."
)

def build_messages(user_query: str, retrieved_context: str):
    """Formato simple de prompt para in-context RAG + chat."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Context (may be useful):\n{retrieved_context}"},
        {"role": "user", "content": user_query},
    ]

# ===================== Estado =====================
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "assistant", "content": "¡Hola! Streaming ON. Pregúntame lo que quieras 😊"}
    ]
if "timings" not in st.session_state:
    st.session_state.timings = {}  # {model_name: [secs,...]}

st.title("💬 RAG + Ollama — Streaming en tiempo real")
st.caption("Muestra tokens a medida que se generan, tokens/s y tiempos promedio por modelo.")

# Historial
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

# ===================== Métricas en sidebar =====================
st.sidebar.subheader("📈 Promedios")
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

# ===================== Chat input =====================
user_input = st.chat_input("Escribe tu pregunta...")
if user_input:
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # 1) Recuperar contexto
    ctx, _ = retrieve_context(user_input, k=3)
    msgs = build_messages(user_input, ctx)

    # 2) Preparar contenedores para streaming
    llm = make_llm()
    placeholder = st.chat_message("assistant")
    stream_box = placeholder.empty()
    stats_box = placeholder.empty()

    # 3) Streaming: generador y métricas live
    start = time.perf_counter()
    first_token_time = None
    text = ""
    tokens_generated = 0

    def approx_token_count(s: str) -> int:
        # aproximación rápida: 1 token ≈ 4 caracteres (promedio razonable para inglés/español)
        return max(1, math.ceil(len(s) / 4))

    for chunk in llm.stream(msgs):    # <- token streaming real
        delta = getattr(chunk, "content", None) or ""
        if not delta:
            continue

        if first_token_time is None:
            first_token_time = time.perf_counter()

        text += delta
        tokens_generated = approx_token_count(text)

        # pintar mientras escribe
        stream_box.markdown(text)

        # actualizar métricas live
        now = time.perf_counter()
        elapsed_live = now - start
        # sólo calculamos t/s después del primer token
        if first_token_time:
            gen_time = now - first_token_time
            tps = tokens_generated / gen_time if gen_time > 0 else 0.0
        else:
            gen_time, tps = 0.0, 0.0

        stats_box.caption(
            f"⏱️ total: {elapsed_live:.2f}s · ⏳ latencia primer token: "
            f"{(first_token_time - start) if first_token_time else 0.0:.2f}s · "
            f"🧮 tokens≈ {tokens_generated} · ⚡ {tps:.1f} tok/s · "
            f"🧠 modelo: `{model_name}` · keep_alive={keep_alive_minutes}m"
        )

    # 4) Cierre y guardado
    total_elapsed = time.perf_counter() - start
    st.session_state.messages.append({"role": "assistant", "content": text})
    st.session_state.timings.setdefault(model_name, []).append(total_elapsed)

# ===================== Controles =====================
c1, c2, c3 = st.columns(3)
with c1:
    if st.button("🧹 Limpiar chat"):
        st.session_state.messages = [
            {"role": "assistant", "content": "Chat reiniciado. Streaming listo 🚀"}
        ]
        st.rerun()
with c2:
    if st.button("🔁 Reindexar (forzar)"):
        import shutil
        try:
            persist_dir = "./chroma_db_ollama"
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
