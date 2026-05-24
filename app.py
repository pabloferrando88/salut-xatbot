import re
import time

import streamlit as st
import chromadb
from openai import OpenAI

from config import (
    OPENAI_BASE_URL,
    OPENROUTER_API_KEY,
    LLM_MODEL,
    EMBEDDING_MODEL,
    CHROMA_DIR,
    TOP_K,
    MAX_HISTORY_MESSAGES,
)
from classifier import classify_intent, get_response_for_intent, NON_HEALTH_SYSTEM_PROMPT

st.set_page_config(
    page_title="Salut Xatbot",
    page_icon="🏥",
    layout="centered",
)

SYSTEM_PROMPT = (
    "Ets un assistent de salut que respon preguntes sobre salut i el sistema sanitari català. "
    "Respon sempre en català. Utilitza el Context proporcionat per a informació factual. "
    "Tens memòria de la conversa: utilitza l'historial per entendre preguntes que fan "
    "referència a coses que s'han dit anteriorment. "
    "Sigues clar, concís i amable. Si no tens informació suficient al Context per respondre, "
    "digues honestament que no ho saps. "
    "Al final de la resposta, inclou la secció **Fonts:** amb els enllaços de les fonts utilitzades."
)


@st.cache_resource
def init_chroma() -> chromadb.Collection:
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    return chroma_client.get_collection("canalsalut")


@st.cache_resource
def init_openai() -> OpenAI:
    return OpenAI(base_url=OPENAI_BASE_URL, api_key=OPENROUTER_API_KEY)


def search_chunks(collection: chromadb.Collection, client: OpenAI, query: str, k: int) -> list[dict]:
    resp = client.embeddings.create(model=EMBEDDING_MODEL, input=[query])
    query_emb = resp.data[0].embedding

    results = collection.query(query_embeddings=[query_emb], n_results=k)

    chunks = []
    if results["documents"] and results["documents"][0]:
        for i in range(len(results["documents"][0])):
            chunks.append({
                "text": results["documents"][0][i],
                "title": results["metadatas"][0][i]["title"],
                "url": results["metadatas"][0][i]["url"],
                "score": results["distances"][0][i] if results.get("distances") else None,
            })
    return chunks


def build_context(chunks: list[dict]) -> str:
    parts = []
    seen_urls = set()
    for c in chunks:
        if c["url"] not in seen_urls:
            seen_urls.add(c["url"])
        parts.append(f"{c['text']}\nFont: {c['url']}")
    return "\n\n---\n\n".join(parts)


def extract_sources(answer: str, chunks: list[dict]) -> list[dict]:
    sources = []
    seen_urls = set()
    for c in chunks:
        if c["url"] not in seen_urls:
            seen_urls.add(c["url"])
            sources.append({"title": c["title"], "url": c["url"]})
    return sources


def clean_history_message(msg: dict) -> dict:
    if msg["role"] == "assistant":
        content = msg["content"]
        idx = content.find("\n\n---\n**Fonts:**")
        if idx != -1:
            content = content[:idx]
        return {"role": "assistant", "content": content}
    return msg


def main():
    st.title("🏥 Salut Xatbot")
    st.markdown(
        "Pregunta sobre salut i el sistema sanitari català. "
        "Les respostes es basen en el web [Canal Salut](https://canalsalut.gencat.cat/ca/inici/)."
    )

    try:
        collection = init_chroma()
        client = init_openai()
    except Exception as e:
        st.error(f"Error d'inicialització: {e}")
        st.info("Assegura't d'haver executat `python crawler.py` i `python indexer.py` primer.")
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Fes una pregunta sobre salut..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            intent = classify_intent(prompt, client)

            if intent != "health":
                if intent == "non_health":
                    placeholder = st.empty()
                    full_response = ""
                    stream = client.chat.completions.create(
                        model=LLM_MODEL,
                        messages=[
                            {"role": "system", "content": NON_HEALTH_SYSTEM_PROMPT},
                            {"role": "user", "content": prompt},
                        ],
                        stream=True,
                        temperature=0.3,
                        max_tokens=256,
                    )
                    for chunk in stream:
                        if chunk.choices and chunk.choices[0].delta.content:
                            full_response += chunk.choices[0].delta.content
                            placeholder.markdown(full_response + "▌")
                    placeholder.markdown(full_response)
                else:
                    response = get_response_for_intent(intent, client, prompt)
                    st.markdown(response)
                    full_response = response
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                return

            status = st.status("Buscant informació...")
            try:
                chunks = search_chunks(collection, client, prompt, TOP_K)
                status.update(label=f"Trobats {len(chunks)} fragments rellevants", state="running")

                context = build_context(chunks)

                history = st.session_state.messages[:-1]
                if len(history) > MAX_HISTORY_MESSAGES:
                    history = history[-MAX_HISTORY_MESSAGES:]
                history = [clean_history_message(m) for m in history]

                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    *history,
                    {"role": "user", "content": f"Context:\n{context}\n\nPregunta: {prompt}"},
                ]

                status.update(label="Generant resposta...")

                full_response = ""
                placeholder = st.empty()

                stream = client.chat.completions.create(
                    model=LLM_MODEL,
                    messages=messages,
                    stream=True,
                    temperature=0.3,
                )

                for chunk in stream:
                    if chunk.choices and chunk.choices[0].delta.content:
                        full_response += chunk.choices[0].delta.content
                        placeholder.markdown(full_response + "▌")

                sources = extract_sources(full_response, chunks)
                if sources:
                    full_response += "\n\n---\n**Fonts:**\n"
                    for s in sources:
                        full_response += f"- [{s['title']}]({s['url']})\n"

                placeholder.markdown(full_response)
                status.update(label="Resposta generada", state="complete")

            except Exception as e:
                status.update(label="Error", state="error")
                st.error(f"Error: {e}")
                full_response = f"Ho sento, hi ha hagut un error: {e}"

            st.session_state.messages.append({"role": "assistant", "content": full_response})


if __name__ == "__main__":
    main()
