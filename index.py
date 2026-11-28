import sys
from pathlib import Path

# Ensure root and backend directories are always importable on Vercel
ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.main import app