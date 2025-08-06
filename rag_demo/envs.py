import os

import dotenv

dotenv.load_dotenv()

LM_BASE_URL = os.environ.get("LM_BASE_URL", "")
LM_MODEL_NAME = os.environ.get("LM_MODEL_NAME", "")
EMBEDDING_URL = os.environ.get("EMBEDDING_URL", "")
EMBEDDING_MODEL_NAME = os.environ.get("EMBEDDING_MODEL_NAME", "")
TEACHER_LM_URL = os.environ.get("TEACHER_LM_URL", "")
TEACHER_LM_MODEL_NAME = os.environ.get("TEACHER_LM_MODEL_NAME", "")
TRAINED_PROGRAM = os.environ.get("TRAINED_PROGRAM", "")
QDRANT_DB_URL = os.environ.get("QDRANT_DB_URL", "")
QDRANT_DB_COLLECTION_NAME = os.environ.get("QDRANT_DB_COLLECTION_NAME", "")
