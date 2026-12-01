"""Step 7: text -> mood(s). Keyword matcher (baseline) vs. pretrained sentence model (learned).

The defined mapping (Rule 2):  prompt -> matched written mood description(s) -> mood(s)
-> audio-feature target (mood_target) -> song retrieval (playlist.py).
The sentence model compares the prompt ONLY with the six mood description texts. No embedding is
ever compared with an audio-feature vector.

Run: python -m src.text_matchers      (runs both matchers on the 10 DEV prompts)
"""
import re
from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np

from src import config


@dataclass
class MoodMatch:
    method: str                       # "keyword" | "sentence"
    moods: list[str]                  # [] = no match, 1 mood, or 2 moods (blend)
    scores: dict = field(default_factory=dict)   # keyword hits or cosine similarities per mood
    detail: str = ""

    @property
    def is_blend(self) -> bool:
        return len(self.moods) == 2

    @property
    def label(self) -> str:
        return " + ".join(self.moods) if self.moods else "no match"


# ----------------------------------------------------------------------------- keyword baseline
def keyword_match(prompt: str) -> MoodMatch:
    text = prompt.lower()
    hits = {}
    for mood, words in config.MOOD_KEYWORDS.items():
        found = [w for w in words if re.search(rf"\b{re.escape(w)}\b", text)]
        if found:
            hits[mood] = found
    scores = {m: len(hits.get(m, [])) for m in config.MOOD_NAMES}
    if not hits:
        return MoodMatch("keyword", [], scores, "no keyword hits")
    best = max(scores.values())
    tied = [m for m in config.MOOD_NAMES if scores[m] == best]
    ranked = sorted(hits, key=lambda m: -scores[m])
    if len(tied) >= 2:                 # two moods hit equally -> blend of the first two (in prompt order)
        tied = sorted(tied, key=lambda m: min(text.find(w) for w in hits[m]))[:2]
        return MoodMatch("keyword", tied, scores, f"tie: {', '.join(f'{m}={hits[m]}' for m in tied)}")
    return MoodMatch("keyword", [ranked[0]], scores, f"{ranked[0]}={hits[ranked[0]]}")


# ----------------------------------------------------------------------------- sentence model
@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(config.SENTENCE_MODEL, device="cpu")


def description_texts(mood: str) -> list[str]:
    """The texts a mood is matched against: a one-line name ("Chill music.") plus each sentence of its
    written description paragraph. A prompt's similarity to a mood = its best match among these texts."""
    sentences = [s.strip() for s in re.split(r"(?<=\.)\s+", config.MOODS[mood]["description"]) if s.strip()]
    return [f"{mood.capitalize()} music."] + sentences


@lru_cache(maxsize=1)
def _description_embeddings() -> dict:
    return {m: _model().encode(description_texts(m), normalize_embeddings=True) for m in config.MOOD_NAMES}


def mood_similarities(text: str) -> np.ndarray:
    """Cosine similarity between a piece of text and each mood's description texts (text vs. text only)."""
    q = _model().encode([text], normalize_embeddings=True)[0]
    emb = _description_embeddings()
    return np.array([float((emb[m] @ q).max()) for m in config.MOOD_NAMES])


def sentence_match(prompt: str, margin: float = config.BLEND_MARGIN) -> MoodMatch:
    sims = mood_similarities(prompt)
    scores = {m: round(float(s), 4) for m, s in zip(config.MOOD_NAMES, sims)}
    order = np.argsort(-sims)
    top1, top2 = config.MOOD_NAMES[order[0]], config.MOOD_NAMES[order[1]]
    gap = float(sims[order[0]] - sims[order[1]])

    # 1) mixed prompt written as two clauses ("chill but focused"): match each clause on its own;
    #    two clauses that confidently pick two different moods -> blend of those moods.
    clauses = [c for c in re.split(config.CLAUSE_SPLIT, prompt.strip(), flags=re.I) if c.strip()]
    if len(clauses) >= 2:
        picked = []
        for c in clauses:
            cs = mood_similarities(c)
            co = np.argsort(-cs)
            if cs[co[0]] - cs[co[1]] > config.CLAUSE_MIN_GAP:
                picked.append(config.MOOD_NAMES[co[0]])
        picked = list(dict.fromkeys(picked))
        if len(picked) >= 2:
            return MoodMatch("sentence", picked[:2], scores, f"blend: clauses picked {picked[0]} and {picked[1]}")

    # 2) whole prompt: top-2 moods nearly tied -> blend; otherwise the single best mood
    if gap <= margin:
        return MoodMatch("sentence", [top1, top2], scores, f"blend: gap {gap:.3f} <= margin {margin}")
    return MoodMatch("sentence", [top1], scores, f"gap to 2nd ({top2}) {gap:.3f} > margin {margin}")


def match(prompt: str, method: str) -> MoodMatch:
    return keyword_match(prompt) if method == "keyword" else sentence_match(prompt)


# ----------------------------------------------------------------------------- mood(s) -> audio target
def mood_target(moods: list[str]) -> dict:
    """Defined mapping from matched mood(s) to an audio-feature target. Blend = average of the two targets."""
    if not moods:
        raise ValueError("no mood matched")
    return {f: float(np.mean([config.MOODS[m]["target"][f] for m in moods])) for f in config.AUDIO_FEATURES}


def is_correct(pred: MoodMatch, item: dict) -> bool:
    """Blend label -> must return exactly those two moods. Single label -> predicted (primary) mood must be
    the label or an accepted alternative, and the prediction must not be a blend with an unrelated mood."""
    label, accept = item["label"], set(item["label"]) | set(item.get("accept", []))
    if len(label) == 2:
        return set(pred.moods) == set(label)
    return bool(pred.moods) and set(pred.moods) <= accept


def main():
    import pandas as pd
    rows = []
    for item in config.DEV_PROMPTS:
        for method in ("keyword", "sentence"):
            p = match(item["prompt"], method)
            rows.append({"prompt": item["prompt"], "expected": " + ".join(item["label"]) +
                         (f" (or {', '.join(item['accept'])})" if item.get("accept") else ""),
                         "method": method, "matched": p.label, "correct": is_correct(p, item), "detail": p.detail})
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    for method in ("keyword", "sentence"):
        r = res[res.method == method]
        print(f"\n{method.upper()} matcher on 10 DEV prompts: {r.correct.sum()}/10 correct")
        print(r[["prompt", "expected", "matched", "correct", "detail"]].to_string(index=False))
    print("\nSentence similarities (dev prompts):")
    for item in config.DEV_PROMPTS:
        p = sentence_match(item["prompt"])
        print(f"  {item['prompt'][:42]:42s} " + "  ".join(f"{m}={s:.3f}" for m, s in sorted(p.scores.items(), key=lambda x: -x[1])))
    config.RESULTS_DIR.mkdir(exist_ok=True)
    res.to_csv(config.RESULTS_DIR / "text_matchers_dev.csv", index=False)
    print("\nsaved results/text_matchers_dev.csv")


if __name__ == "__main__":
    main()
