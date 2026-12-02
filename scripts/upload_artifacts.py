"""Upload the precomputed data/models to the private Hugging Face repo the deployed app downloads from.

Usage (after `hf auth login`):  python scripts/upload_artifacts.py
Run it again only if the artifacts change (they don't: the models and results are final).
"""
import sys
from pathlib import Path

from huggingface_hub import HfApi, get_token

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.artifacts import NEEDED, missing  # noqa: E402

if missing():
    sys.exit(f"Missing local artifacts {missing()}. Run the rebuild commands in README.md first.")
if not get_token():
    sys.exit("Not logged in to Hugging Face. Run `hf auth login` first.")
api = HfApi()
api.create_repo(config.ARTIFACTS_REPO, repo_type="model", private=True, exist_ok=True)
api.upload_folder(repo_id=config.ARTIFACTS_REPO, repo_type="model", folder_path=ROOT, allow_patterns=NEEDED,
                  commit_message="VibeCheck precomputed data and models")
print(f"Uploaded {len(NEEDED)} files to the private repo https://huggingface.co/{config.ARTIFACTS_REPO}")
