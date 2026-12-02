"""Upload VibeCheck (code + the precomputed data/models the app needs) to a Hugging Face Space.

The GitHub repo keeps data/ and models/ out (see .gitignore); the Space needs them, so this script uploads the
app code from this folder together with the exact local artifacts, with no retraining. Large files (fingerprints,
~21 MB) are handled by huggingface_hub, so git-lfs is not needed.

Usage (after `hf auth login` with a WRITE token, or with HF_TOKEN set):
    python scripts/deploy_to_space.py <hf-username>/vibecheck [--responses-dataset <hf-username>/vibecheck-responses]

--responses-dataset also stores the Space secret HF_TOKEN (your token) and the variable RESPONSES_DATASET, so real
taste-test responses survive Space restarts (they are synced to that PRIVATE dataset repo).
"""
import argparse
import sys
from pathlib import Path

from huggingface_hub import HfApi, get_token

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402

NEEDED = ["data/tracks_clean.parquet", "data/split_assignments.csv", "models/scaler.pkl", "models/mlp.pt",
          "models/fingerprints.npy", "models/logreg.pkl"]
UPLOAD = ["app.py", "requirements.txt", "src/*.py", "results/*", "assets/*", *NEEDED]
SKIP = ["results/listener_responses_*.csv", "**/__pycache__/**"]   # never upload local responses

SPACE_HEADER = f"""---
title: VibeCheck
emoji: 🎧
colorFrom: green
colorTo: gray
sdk: streamlit
sdk_version: 1.68.0
python_version: "3.12"
app_file: app.py
pinned: false
short_description: Type a mood, get a playlist of 20 songs that fit it
---

"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("space", help="<hf-username>/vibecheck")
    ap.add_argument("--responses-dataset", help="<hf-username>/vibecheck-responses (private dataset for taste-test responses)")
    args = ap.parse_args()

    missing = [f for f in NEEDED if not (ROOT / f).exists()]
    if missing:
        sys.exit(f"Missing local artifacts {missing}. Run the rebuild commands in README.md first.")
    token = get_token()
    if not token:
        sys.exit("Not logged in to Hugging Face. Run `hf auth login` (WRITE token) or set HF_TOKEN.")

    api = HfApi(token=token)
    api.create_repo(args.space, repo_type="space", space_sdk="streamlit", exist_ok=True)
    print(f"Uploading code + artifacts to https://huggingface.co/spaces/{args.space} …")
    api.upload_folder(repo_id=args.space, repo_type="space", folder_path=ROOT, allow_patterns=UPLOAD,
                      ignore_patterns=SKIP, commit_message="Deploy VibeCheck")
    readme = SPACE_HEADER + (ROOT / "README.md").read_text()
    api.upload_file(path_or_fileobj=readme.encode(), path_in_repo="README.md", repo_id=args.space,
                    repo_type="space", commit_message="Space README with Streamlit config")

    if args.responses_dataset:
        api.create_repo(args.responses_dataset, repo_type="dataset", private=True, exist_ok=True)
        api.add_space_secret(args.space, "HF_TOKEN", token)
        api.add_space_variable(args.space, "RESPONSES_DATASET", args.responses_dataset)
        print(f"Responses will be saved to the private dataset {args.responses_dataset}.")

    user, name = args.space.split("/")
    print(f"\nDone. The Space builds in a few minutes.\n  Space page: https://huggingface.co/spaces/{args.space}\n"
          f"  App URL (use this for APP_URL): https://{user.lower()}-{name.lower().replace('_', '-')}.hf.space")
    if not config.APP_URL:
        print("Next: tell Claude the App URL so it can set APP_URL and make the QR code, then run this script again.")


if __name__ == "__main__":
    main()
