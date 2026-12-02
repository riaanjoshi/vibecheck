"""Where real taste-test (listener review) responses are stored. Infrastructure only, not an ML method.

- Locally: appended to results/listener_responses_<set>.csv (same file as before).
- On Hugging Face Spaces: Space storage is wiped on every restart, so when the Space has the secret HF_TOKEN
  and the variable RESPONSES_DATASET (e.g. "riaanjoshi/vibecheck-responses", a PRIVATE dataset repo),
  every submission is also written as its own small CSV under responses_store/<set>/ and a
  huggingface_hub CommitScheduler uploads that folder to the dataset repo every minute. On startup the
  existing files are downloaded first, so the counts survive restarts.

Simulated pipeline-test data (results/listener_responses_dev_SIMULATED.csv) is never read here.
Submissions marked as a test (is_test=True) are stored but excluded from the real counts.
"""
import os
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src import config

STORE = config.ROOT / "responses_store"
COLUMNS = ["listener_id", "pair_id", "choice", "is_test", "submitted_at"]


def local_path(set_name: str) -> Path:
    return config.RESULTS_DIR / f"listener_responses_{set_name}.csv"


def remote_repo() -> str | None:
    return os.environ.get("RESPONSES_DATASET") if os.environ.get("HF_TOKEN") else None


@lru_cache(maxsize=1)
def _scheduler():
    """Start syncing responses_store/ to the private dataset repo (Spaces only)."""
    repo = remote_repo()
    if not repo:
        return None
    from huggingface_hub import CommitScheduler, snapshot_download
    STORE.mkdir(exist_ok=True)
    try:
        snapshot_download(repo_id=repo, repo_type="dataset", local_dir=STORE, token=os.environ["HF_TOKEN"])
    except Exception:
        pass                                   # empty or new repo: nothing to restore yet
    return CommitScheduler(repo_id=repo, repo_type="dataset", folder_path=STORE, every=1,
                           private=True, token=os.environ["HF_TOKEN"])


def storage_label() -> str:
    return f"private dataset {remote_repo()}" if remote_repo() else f"local file {local_path('final').name}"


def save(set_name: str, listener_id: str, answers: dict, is_test: bool = False) -> int:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = pd.DataFrame([{"listener_id": listener_id, "pair_id": k, "choice": v, "is_test": bool(is_test),
                          "submitted_at": now} for k, v in answers.items()], columns=COLUMNS)
    path = local_path(set_name)
    rows.to_csv(path, mode="a", header=not path.exists(), index=False)
    sched = _scheduler()
    if sched is not None:
        folder = STORE / set_name
        folder.mkdir(parents=True, exist_ok=True)
        with sched.lock:
            rows.to_csv(folder / f"{now[:19].replace(':', '')}_{uuid.uuid4().hex[:8]}.csv", index=False)
    return len(rows)


def load(set_name: str, include_tests: bool = False) -> pd.DataFrame:
    """All stored responses for a prompt set (remote store if configured, else the local file)."""
    frames = []
    if remote_repo():
        _scheduler()
        frames += [pd.read_csv(f) for f in sorted((STORE / set_name).glob("*.csv"))]
    elif local_path(set_name).exists():
        frames.append(pd.read_csv(local_path(set_name)))
    if not frames:
        return pd.DataFrame(columns=COLUMNS)
    df = pd.concat(frames, ignore_index=True)
    df["is_test"] = df.get("is_test", False)
    df["is_test"] = df["is_test"].fillna(False).astype(str).str.lower().isin(["true", "1"])
    return df if include_tests else df[~df["is_test"]]
