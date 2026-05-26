---
title: Xatbot Canal Salut
emoji: 🏥
colorFrom: blue
colorTo: green
sdk: streamlit
sdk_version: 1.57.0
app_file: app.py
pinned: false
---

# Xatbot Canal Salut 🏥

Assistent conversacional basat en **RAG** (Retrieval-Augmented Generation) que respon preguntes sobre salut i el sistema sanitari català exclusivament a partir del web [Canal Salut](https://canalsalut.gencat.cat) de la Generalitat de Catalunya.

## Arquitectura

```
crawler.py  ──>  data/pages.json  ──>  indexer.py  ──>  data/chroma_db/  ──>  app.py
                                                                               │
classifier.py  ────────────────────────────────────────────────────────────────┘
```

| Component | Funció |
|---|---|
| **`crawler.py`** | Recorre el web Canal Salut via Wayback Machine, n'extreu i neteja el text |
| **`indexer.py`** | Segmenta el text en fragments, genera embeddings (OpenRouter) i els indexa a ChromaDB |
| **`classifier.py`** | Classifica la intenció de l'usuari (salut, no salut, salutació, maliciós, etc.) |
| **`app.py`** | Interfície Streamlit amb cerca semàntica (RAG) i xat amb l'LLM |

**Models emprats:**
- Embeddings: `openai/text-embedding-3-small` via OpenRouter
- Xat: `deepseek/deepseek-v4-flash` via OpenRouter
- Classificador: `mistralai/mistral-small-3.2-24b-instruct` via OpenRouter

## Requisits

- Python ≥ 3.14
- Clau d'API d'[OpenRouter](https://openrouter.ai) (variable d'entorn `OPENROUTER_API_KEY`)

## Instal·lació i ús local

```bash
# 1. Clonar el repositori
git clone <repo>
cd xatbot-canal-salut

# 2. Crear i activar l'entorn virtual
python -m venv .venv
source .venv/bin/activate

# 3. Instal·lar dependències
pip install -r requirements.txt

# 4. Configurar la clau d'API
cp .env.example .env
# Editar .env i posar la clau d'OpenRouter

# 5. Indexar el contingut (opcional — el repositori ja inclou dades preindexades)
python crawler.py    # ~minuts, només cal si es vol actualitzar el contingut
python indexer.py    # ~minuts, només cal si es torna a executar el crawler

# 6. Executar l'aplicació
streamlit run app.py
```

## Desplegament a Hugging Face Spaces

L'aplicació es pot desplegar directament des de GitHub a Hugging Face Spaces.

### Pas a pas

1. **Pujar el repositori a GitHub** (si no ho està ja):
   ```bash
   git remote add origin https://github.com/<usuari>/salut-xatbot.git
   git push -u origin main
   ```

2. **Crear un Space a Hugging Face**:
   - Ves a https://huggingface.co/new-space
   - **Space name**: `xatbot-canal-salut` (o el nom que vulguis)
   - **License**: MIT (o la que prefereixis)
   - **Space SDK**: selecciona **Streamlit**
   - **Space hardware**: Free (té suficient)
   - **Visibilitat**: pública o privada

3. **Connectar amb GitHub**:
   - A la configuració del Space, ves a la pestanya **Settings**
   - A **Repository > Mirror this Space from a GitHub repository**
   - Selecciona el repositori `xatbot-canal-salut`
   - HF sincronitzarà automàticament els canvis des de GitHub

4. **Configurar secrets**:
   - A **Settings > Repository secrets**
   - Afegeix: `OPENROUTER_API_KEY` = la teva clau d'API d'OpenRouter

5. **Desplegament**:
   - HF Spaces construirà i desplegarà l'app automàticament
   - En acabar, l'app serà visible a `https://<usuari>-xatbot-canal-salut.hf.space`

### Nota sobre les dades

El repositori ja conté `data/pages.json` i `data/chroma_db/` amb el contingut precrawlejat i preindexat. No cal executar el crawler ni l'indexador al Space. Si vols actualitzar les dades, executa `python crawler.py && python indexer.py` localment i puja els canvis.

## Estructura del projecte

```
xatbot-canal-salut/
├── app.py                 # Interfície Streamlit (RAG + xat)
├── classifier.py          # Classificador d'intencions
├── config.py              # Configuració central
├── crawler.py             # Crawler del web Canal Salut
├── indexer.py             # Indexador a ChromaDB
├── data/
│   ├── pages.json         # Pàgines crawlejades
│   └── chroma_db/         # Base de dades vectorial
├── requirements.txt       # Dependències Python
├── .env.example           # Plantilla per a variables d'entorn
└── README.md
```

## Limitacions

- **No substitueix** el consell d'un professional sanitari
- El coneixement es limita al contingut del web Canal Salut en el moment de l'última crawlejada
- Les respostes poden contenir imprecisions pròpies dels models d'LLM

## Llicència

MIT
