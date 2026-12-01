"""Forgiving song search for the app's "Pick a song" mode (UI helper, not an ML method).

Always returns something:
  1. exact: every word of the query appears in "title + artists" (any order, punctuation/case ignored)
  2. suggest: no exact match -> "did you mean": songs matching the most query words, with typo-tolerant word
     matching (difflib close matches, e.g. "nickleback" -> "nickelback")
  3. popular: nothing matched at all -> the most popular songs, so the user can still pick a seed

Run: python -m src.search "21 savage bank account"
"""
import difflib
import re
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

STOPWORDS = {"the", "a", "an", "by", "feat", "ft", "featuring", "and", "of", "with", "song", "remix", "version"}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text)).lower().replace("&", " and ")
    text = re.sub(r"[^\w\s]", " ", text)          # drop punctuation, keep letters/digits in any script
    return re.sub(r"\s+", " ", text).strip()


@dataclass
class SearchResult:
    kind: str            # "exact" | "suggest" | "popular" | "empty"
    rows: list           # dataframe index labels, best first
    message: str = ""
    corrected: dict = None   # query word -> words it was matched to (for typos)


class SongSearch:
    def __init__(self, df: pd.DataFrame):
        self.df = df
        self.title = df["track_name"].map(normalize).values
        self.text = (df["track_name"] + " " + df["artists"].str.replace(";", " ")).map(normalize)
        self.pop = df["popularity"].values
        self.index = defaultdict(set)
        for i, t in enumerate(self.text.values):
            for w in set(t.split()):
                self.index[w].add(i)
        self.by_first = defaultdict(list)
        for w in self.index:
            self.by_first[w[0]].append(w)

    def _rank(self, pos, query_norm):
        pos = np.asarray(list(pos))
        exact_title = np.array([self.title[i] == query_norm or query_norm.startswith(self.title[i] + " ")
                                or query_norm.endswith(" " + self.title[i]) for i in pos])
        order = np.lexsort((-self.pop[pos], ~exact_title))
        return pos[order]

    def _close(self, word):
        if word in self.index:
            return {word}
        if len(word) < 3 or not word[0].isalnum():
            return set()
        return set(difflib.get_close_matches(word, self.by_first.get(word[0], []), n=4, cutoff=0.78))

    def search(self, query: str, k: int = 25) -> SearchResult:
        q = normalize(query)
        words = q.split()
        labels = self.df.index.values
        if not words:
            top = np.argsort(-self.pop)[:k]
            return SearchResult("empty", list(labels[top]), "Type a song or artist, or pick a popular song below.")

        # 1) exact: every query word is a substring of title + artists
        mask = np.ones(len(self.text), dtype=bool)
        for w in words:
            mask &= self.text.str.contains(w, regex=False).values
        if mask.any():
            pos = self._rank(np.flatnonzero(mask), q)[:k]
            return SearchResult("exact", list(labels[pos]))

        # 2) suggest: score songs by how many query words they contain (typo-tolerant)
        content = [w for w in words if w not in STOPWORDS] or words
        score = np.zeros(len(self.text))
        corrected = {}
        for w in content:
            close = self._close(w)
            if close and close != {w}:
                corrected[w] = sorted(close)
            hit = set().union(*(self.index[c] for c in close)) if close else set()
            if not hit:                                   # partial word, e.g. "acc" -> substring match
                hit = set(np.flatnonzero(self.text.str.contains(w, regex=False).values)) if len(w) >= 3 else set()
            if hit:
                score[list(hit)] += 1
        if score.max() > 0:
            best = score.max()
            cand = np.flatnonzero(score >= max(1, best - 1)) if best >= 2 else np.flatnonzero(score == best)
            cand = cand[np.lexsort((-self.pop[cand], -score[cand]))][:k]
            fixes = "; ".join(f"“{w}” → {', '.join(c)}" for w, c in corrected.items())
            msg = (f"No exact match for “{query.strip()}” in the {len(self.df):,}-song catalog. It may not be in "
                   f"this dataset (a fixed Spotify snapshot). Did you mean one of these?"
                   + (f" (spelling matched: {fixes})" if fixes else ""))
            return SearchResult("suggest", list(labels[cand]), msg, corrected)

        # 3) nothing at all -> popular songs
        top = np.argsort(-self.pop)[:k]
        return SearchResult("popular", list(labels[top]),
                            f"Couldn't find anything like “{query.strip()}” in the catalog. Here are popular songs "
                            f"to start from instead.")


if __name__ == "__main__":
    from src.features import load_tracks
    df = load_tracks()
    s = SongSearch(df)
    for q in sys.argv[1:] or ["21 savage bank account"]:
        r = s.search(q)
        print(f"\n{q!r} -> {r.kind}. {r.message}")
        for i in r.rows[:5]:
            print(f"   {df.at[i, 'track_name']} · {df.at[i, 'artists']}")
