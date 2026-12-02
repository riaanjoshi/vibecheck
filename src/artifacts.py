"""Make sure the precomputed data/models exist before the app starts (deployment helper, not an ML method).

data/ and models/ are kept out of GitHub. Locally they already exist. On Streamlit Community Cloud the app
downloads the exact same files from the private Hugging Face repo config.ARTIFACTS_REPO, using the HF_TOKEN
secret. Nothing is retrained or recomputed.
"""
import os

from src import config

NEEDED = ["data/tracks_clean.parquet", "data/split_assignments.csv", "models/scaler.pkl", "models/mlp.pt",
          "models/fingerprints.npy", "models/logreg.pkl"]


def missing() -> list[str]:
    return [f for f in NEEDED if not (config.ROOT / f).exists()]


def ensure() -> list[str]:
    """Download any missing artifact; returns the list of files that were downloaded."""
    need = missing()
    if not need:
        return []
    from huggingface_hub import hf_hub_download
    token = os.environ.get("HF_TOKEN", "").strip()
    if not token:
        raise RuntimeError("No HF_TOKEN secret found. Add HF_TOKEN in the app's Settings → Secrets, then reboot the app.")
    try:
        for f in need:
            hf_hub_download(repo_id=config.ARTIFACTS_REPO, repo_type="model", filename=f,
                            local_dir=config.ROOT, token=token)
    except Exception as e:
        raise RuntimeError(f"HF_TOKEN was found (starts with {token[:5]}…) but could not read the private repo "
                           f"{config.ARTIFACTS_REPO} ({type(e).__name__}). Check the token is pasted exactly and can "
                           f"read your repos.") from e
    still = missing()
    if still:
        raise RuntimeError(f"Could not get {still} from {config.ARTIFACTS_REPO}")
    return need
