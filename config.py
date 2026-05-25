from dotenv import load_dotenv
import os

load_dotenv()

OPENAI_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

LLM_MODEL = "deepseek/deepseek-v4-flash"
CLASSIFIER_MODEL = "mistralai/mistral-small-3.2-24b-instruct"
EMBEDDING_MODEL = "openai/text-embedding-3-small"

CHUNK_SIZE = 800
CHUNK_OVERLAP = 200
TOP_K = 5

DATA_DIR = "data"
CHROMA_DIR = f"{DATA_DIR}/chroma_db"
PAGES_FILE = f"{DATA_DIR}/pages.json"

MAX_HISTORY_MESSAGES = 6
