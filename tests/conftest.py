import os
import sys
import tempfile
from pathlib import Path

# Run the tests against a throwaway SQLite file, never the real database.
# This must be set before config.settings is imported.
_db_dir = tempfile.mkdtemp(prefix="rag-tests-")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_db_dir) / 'test.db'}"
os.environ.setdefault("LLM_PROVIDER", "mock")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
