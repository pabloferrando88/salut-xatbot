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
    page_title="Xatbot Canal Salut",
    page_icon="🏥",
    layout="centered",
    initial_sidebar_state="collapsed",
)

SYSTEM_PROMPT = (
    "Ets un assistent de salut que respon preguntes sobre salut i el sistema sanitari català. "
    "Respon en la mateixa llengua en què l'usuari t'ha fet la pregunta. "
    "Utilitza el Context proporcionat per a informació factual. "
    "Tens memòria de la conversa: utilitza l'historial per entendre preguntes que fan "
    "referència a coses que s'han dit anteriorment. "
    "Sigues clar, concís i amable. Si no tens informació suficient al Context per respondre, "
    "digues honestament que no ho saps. "
    "Al final de la resposta, inclou la secció **Fonts:** amb la llista de les fonts que has "
    "utilitzat realment, incloent l'enllaç complet i la data d'actualització. Exemple:\n"
    "**Fonts:**\n"
    "- [Títol de la pàgina](url_completa) (consultat: YYYY-MM-DD)"
)


@st.cache_resource
def init_chroma() -> chromadb.Collection:
    chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
    try:
        return chroma_client.get_collection("canalsalut")
    except Exception:
        from indexer import main as run_indexer
        run_indexer()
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
                "title": results["metadatas"][0][i].get("title", ""),
                "url": results["metadatas"][0][i].get("url", ""),
                "date": results["metadatas"][0][i].get("date", ""),
                "score": results["distances"][0][i] if results.get("distances") else None,
            })
    return chunks


def build_context(chunks: list[dict]) -> str:
    parts = []
    seen_urls = set()
    for c in chunks:
        if c["url"] not in seen_urls:
            seen_urls.add(c["url"])
        date_str = f" (consultat: {c['date']})" if c.get("date") else ""
        parts.append(f"{c['text']}\nFont: {c['url']}{date_str}")
    return "\n\n---\n\n".join(parts)


def extract_sources(answer: str, chunks: list[dict]) -> tuple[list[dict], list[dict]]:
    used = []
    unused = []
    seen_urls = set()
    for c in chunks:
        if c["url"] not in seen_urls:
            seen_urls.add(c["url"])
            source = {"title": c["title"], "url": c["url"], "date": c.get("date", "")}
            if c["url"] in answer:
                used.append(source)
            else:
                unused.append(source)
    return used, unused


def clean_history_message(msg: dict) -> dict:
    if msg["role"] == "assistant":
        content = msg["content"]
        for marker in ["\n\n---\n**Altres fonts consultades:**", "\n\n---\n**Fonts:**"]:
            idx = content.find(marker)
            if idx != -1:
                content = content[:idx]
        return {"role": "assistant", "content": content}
    return msg


def _build_augmented_query(prompt: str, history: list[dict], max_exchanges: int = 3) -> str:
    recent = history[-max_exchanges * 2:]
    lines = []
    for m in recent:
        role = "Usuari" if m["role"] == "user" else "Assistent"
        text = m["content"]
        lines.append(f"{role}: {text}")
    lines.append(f"Usuari: {prompt}")
    return "\n".join(lines)


def main():
    with st.sidebar:
        st.markdown("### ℹ️ Sobre el projecte")
        st.markdown(
            "**Xatbot Canal Salut** és un assistent conversacional basat en "
            "[RAG](https://en.wikipedia.org/wiki/Retrieval-augmented_generation) "
            "que respon preguntes sobre salut i el sistema sanitari català "
            "**exclusivament** a partir de contingut del web "
            "[Canal Salut](https://canalsalut.gencat.cat/ca/inici/) "
            "de la Generalitat de Catalunya."
        )
        st.markdown("**Seccions cobertes:**")
        st.markdown(
            "- **Salut A-Z**: informació divulgativa sobre malalties i temes de salut\n"
            "- **Vida saludable**: alimentació, activitat física, salut mental, etc.\n"
            "- **Sistema de salut**: prevenció, detecció, tràmits i rol de la ciutadania"
        )
        st.divider()
        st.caption(
            "Font: [Canal Salut](https://canalsalut.gencat.cat/ca/inici/) — "
            "Generalitat de Catalunya"
        )

    st.title("🏥 Xatbot Canal Salut")
    st.markdown(
        "Pregunta sobre salut i el sistema sanitari català. "
        "Les respostes es basen en el web [Canal Salut](https://canalsalut.gencat.cat/ca/inici/)."
    )
    with st.expander("Avís legal"):
        st.caption(
            "• Les dades provenen del web Canal Salut via Wayback Machine. "
            "Cada font inclou la data de la càpsula corresponent."
        )
        st.caption(
            "• **Privacitat**: Aquest Xatbot Canal Salut, com a demostrador que és, "
            "no pot garantir la confidencialitat de les dades, "
            "que s'envien a APIs externes (OpenRouter). "
            "En cap cas es fa un perfilat de l'usuari."
        )
        st.caption(
            "• Aquest Xatbot Canal Salut no substitueix el consell d'un professional sanitari. "
            "Si tens un problema de salut, consulta el teu metge o truca al "
            "[061 Salut Respon](https://canalsalut.gencat.cat/ca/sistema-salut/rol-ciutadania/que-cal-fer-si/)."
        )

    try:
        collection = init_chroma()
        client = init_openai()
    except Exception as e:
        st.error(f"Error d'inicialització: {e}")
        st.info("Assegura't que la base de dades existeix. Executa `python indexer.py` primer.")
        return

    if "messages" not in st.session_state:
        st.session_state.messages = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Fes una pregunta sobre salut..."):
        if len(prompt) > 1500:
            prompt = prompt[:1500]
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            status = st.status("Analitzant pregunta...")
            intent, language = classify_intent(prompt, client)

            if intent != "health":
                status.update(label="Resposta generada", state="complete")
                if intent == "non_health":
                    placeholder = st.empty()
                    full_response = ""
                    language_hint = f"[Contesta a l'usuari en l'idioma: {language}]\n\n" if language else ""
                    stream = client.chat.completions.create(
                        model=LLM_MODEL,
                        messages=[
                            {"role": "system", "content": NON_HEALTH_SYSTEM_PROMPT},
                            {"role": "user", "content": f"{language_hint}{prompt}"},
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
                    response = get_response_for_intent(intent, client, prompt, language)
                    st.markdown(response)
                    full_response = response
                st.session_state.messages.append({"role": "assistant", "content": full_response})
                return

            status.update(label="Buscant informació...")
            try:
                history = st.session_state.messages[:-1]
                if len(history) > MAX_HISTORY_MESSAGES:
                    history = history[-MAX_HISTORY_MESSAGES:]
                history = [clean_history_message(m) for m in history]

                augmented_query = _build_augmented_query(prompt, history)
                chunks = search_chunks(collection, client, augmented_query, TOP_K)
                status.update(label=f"Trobats {len(chunks)} fragments rellevants", state="running")

                context = build_context(chunks)

                language_hint = f"[Contesta a l'usuari en l'idioma: {language}]\n\n" if language else ""
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    *history,
                    {"role": "user", "content": f"{language_hint}Context:\n{context}\n\nPregunta: {prompt}"},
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

                used_sources, unused_sources = extract_sources(full_response, chunks)
                if unused_sources:
                    full_response += "\n\n---\n**Enllaços relacionats:**\n"
                    for s in unused_sources:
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
