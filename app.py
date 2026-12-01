"""VibeCheck: Type a Mood, Get a Playlist. Streamlit demo (the graded demo; not a notebook).

Three tabs: Try it · How it works · About. Minimal text; extras live in collapsed expanders.
Run: streamlit run app.py
"""
import pandas as pd
import streamlit as st

from src import config
from src.playlist import SPACES, get_engine
from src.text_matchers import match, mood_target

st.set_page_config(page_title="VibeCheck", page_icon="🎧", layout="centered", initial_sidebar_state="collapsed")

MATCHERS = {"sentence": "Sentence model", "keyword": "Keywords (baseline)"}
SPACE_SHORT = {"raw": "Raw features", "learned": "Learned fingerprints"}
EXAMPLES = ["chill but focused", "pregame before the football game", "rainy day in my dorm", "help me fall asleep"]
RES = config.RESULTS_DIR

st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 820px;}
  .vc-sub {color: rgba(128,128,128,0.95); font-size: 0.88rem; margin-top: -0.4rem;}
  .vc-step {padding: 0.35rem 0.8rem; border-left: 3px solid #1DB954; margin-bottom: 0.5rem;}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading…")
def engine():
    eng = get_engine()
    match("warm up", "sentence")
    return eng


@st.cache_resource(show_spinner=False)
def song_search():
    from src.search import SongSearch
    return SongSearch(get_engine().df)


def sub(text):
    st.markdown(f'<div class="vc-sub">{text}</div>', unsafe_allow_html=True)


def fit_text(pl):
    """Per-part box fit. Always labeled as a consistency check."""
    return " · ".join(f"{m} {f['in_box']}/{f['of']}" for m, f in pl.fit.items()) + " in box (consistency check only)"


def table(pl, details=False, compact=False):
    cols = ["rank", "track_name", "artists", "spotify_url"] + ([] if compact else ["match_score", "explanation"])
    if details:
        cols += [c for c in pl.picks.columns if c.startswith("in_") and c.endswith("_box")]
    t = pl.picks[cols].copy()
    t["artists"] = t["artists"].str.replace(";", ", ")
    st.dataframe(t, hide_index=True, width="stretch", height=38 + 35 * len(t), column_config={
        "rank": st.column_config.NumberColumn("#", width="small"),
        "track_name": "Track", "artists": "Artist",
        "spotify_url": st.column_config.LinkColumn("", display_text="▶", width="small"),
        "match_score": st.column_config.NumberColumn("Match", format="%.2f", width="small"),
        "explanation": st.column_config.TextColumn("Why", width="medium"),
        **{c: st.column_config.CheckboxColumn(c[3:-4], width="small") for c in cols if c.startswith("in_")},
    })


def mini(pl):
    if not pl.ok:
        st.caption("No match, no playlist")
        return
    if pl.fit:
        st.caption(fit_text(pl))
    table(pl, compact=True)


TT_SHOW = 5   # songs per playlist in the taste test


def _tracks(cell):
    """'name - artist (https://open.spotify.com/track/ID) || ...' -> [(name, id), ...]"""
    out = []
    for t in cell.split(" || ")[:TT_SHOW]:
        name, url = t.rsplit(" (", 1)
        out.append((name, url.rstrip(")").rsplit("/", 1)[-1]))
    return out


def _player(track_id):
    st.iframe(f"https://open.spotify.com/embed/track/{track_id}?utm_source=generator&theme=0", height=80)


def _tt_answer(pid, choice):
    st.session_state.tt_answers[pid] = choice
    st.session_state.tt_idx += 1


def _tt_restart():
    st.session_state.tt_idx, st.session_state.tt_answers, st.session_state.tt_saved = 0, {}, False


def taste_test():
    """Blind listener review: one prompt at a time, two playlists (A/B, method hidden), play in-page, pick one."""
    from src import listener_review as lr
    sets = ["final", "dev"] if config.FINAL_EVAL_UNLOCKED else ["dev"]
    rset = st.session_state.get("review_set", sets[0])
    if not lr.PAIRS(rset).exists():
        lr.generate_pairs(rset)
    pairs = pd.read_csv(lr.PAIRS(rset))
    for k, v in (("tt_idx", 0), ("tt_answers", {}), ("tt_saved", False)):
        st.session_state.setdefault(k, v)
    i, n = st.session_state.tt_idx, len(pairs)

    if i < n:
        p = pairs.iloc[i]
        st.progress(i / n, text=f"{i + 1} of {n}")
        st.subheader(f"“{p.prompt}”")
        sub("Which playlist fits this mood better? Press play to hear a preview.")
        c1, c2 = st.columns(2)
        for col, side in ((c1, "A"), (c2, "B")):
            with col:
                st.markdown(f"**Playlist {side}**")
                for _, tid in _tracks(p[side]):
                    _player(tid)
        b1, b2, b3 = st.columns([2, 2, 1])
        b1.button("A fits better", key=f"tt_a_{i}", type="primary", width="stretch",
                  on_click=_tt_answer, args=(p.pair_id, "A"))
        b2.button("B fits better", key=f"tt_b_{i}", type="primary", width="stretch",
                  on_click=_tt_answer, args=(p.pair_id, "B"))
        b3.button("Can't tell", key=f"tt_n_{i}", width="stretch", on_click=_tt_answer, args=(p.pair_id, "none"))
    elif not st.session_state.tt_saved:
        st.progress(1.0, text="Done")
        st.subheader("Nice, all done 🎉")
        who = st.text_input("Name", key="listener_id", placeholder="your name", label_visibility="collapsed")
        if st.button("Submit", type="primary", disabled=not who.strip()):
            rows = pd.DataFrame([{"listener_id": who.strip(), "pair_id": k, "choice": v}
                                 for k, v in st.session_state.tt_answers.items()])
            path = lr.RESPONSES(rset)
            rows.to_csv(path, mode="a", header=not path.exists(), index=False)
            st.session_state.tt_saved = True
            st.rerun()
    else:
        st.success("Saved. Thanks for helping!")
        st.button("Start over", on_click=_tt_restart)

    with st.expander("Results"):
        st.radio("Prompt set", sets, key="review_set", horizontal=True, on_change=_tt_restart)
        if lr.RESPONSES(rset).exists():
            st.markdown(lr.summarize(rset, pd.read_csv(lr.RESPONSES(rset))))
        else:
            st.caption("No responses yet.")


def set_prompt():
    if st.session_state.get("example"):
        st.session_state["prompt"] = st.session_state["example"]


# ============================================================================ page
eng = engine()
st.title("🎧 VibeCheck")
sub("Type a mood. Get 20 songs.")
st.write("")

tab_try, tab_how, tab_about = st.tabs(["Try it", "How it works", "About"])

# ---------------------------------------------------------------------------- Try it
with tab_try:
    top = st.columns([3, 1])
    with top[0]:
        mode = st.segmented_control("Mode", ["Mood", "Song", "Taste test"], default="Mood", key="mode",
                                    label_visibility="collapsed") or "Mood"
    with top[1].popover("⚙️ Settings", width="stretch"):
        matcher = st.radio("Text matcher", list(MATCHERS), format_func=MATCHERS.get, key="matcher")
        space = st.radio("Songs", list(SPACES), format_func=SPACE_SHORT.get, key="space")
        details = st.toggle("Details", key="details")

    if mode == "Mood":
        if "prompt" not in st.session_state:
            st.session_state["prompt"] = "chill but focused"
        prompt = st.text_input("Mood", key="prompt", placeholder="chill but focused", label_visibility="collapsed")
        st.pills("Examples", EXAMPLES, key="example", on_change=set_prompt, label_visibility="collapsed")

        pl = eng.build(prompt=prompt, matcher=matcher, space=space)
        if not pl.ok:
            st.warning("No mood found. Try the sentence model in ⚙️ Settings.")
        else:
            mm = pl.match
            st.subheader(" + ".join(m.capitalize() for m in mm.moods))
            sub(fit_text(pl))
            if details:
                st.caption((" · ".join(f"{m} {s:.2f}" for m, s in sorted(mm.scores.items(), key=lambda x: -x[1]))
                            if mm.method == "sentence" else
                            "keyword hits: " + ", ".join(f"{m} {n}" for m, n in mm.scores.items() if n)))
                for note in pl.relaxation:
                    st.caption(f"⚠️ {note}")
            table(pl, details)

            with st.expander("Compare methods"):
                a = eng.build(prompt=prompt, matcher=matcher, space="raw")
                b = eng.build(prompt=prompt, matcher=matcher, space="learned")
                shared = len(set(a.picks.track_id) & set(b.picks.track_id)) if a.ok and b.ok else 0
                st.markdown(f"**Raw vs learned** · {shared}/20 same")
                c1, c2 = st.columns(2)
                with c1:
                    st.caption(SPACE_SHORT["raw"]); mini(a)
                with c2:
                    st.caption(SPACE_SHORT["learned"]); mini(b)
                k = eng.build(prompt=prompt, matcher="keyword", space=space)
                s = eng.build(prompt=prompt, matcher="sentence", space=space)
                st.markdown(f"**Keywords vs sentence model** · `{k.match.label}` vs `{s.match.label}`")
                c1, c2 = st.columns(2)
                with c1:
                    st.caption(MATCHERS["keyword"]); mini(k)
                with c2:
                    st.caption(MATCHERS["sentence"]); mini(s)

            with st.expander("Filtered out, and why"):
                st.caption(f"Comedy and spoken-word tracks (speechiness > {config.SPEECHINESS_MAX}) are always removed. "
                           f"Max 2 songs per artist.")
                if pl.filtered_out:
                    st.dataframe(pd.DataFrame(pl.filtered_out)[["track_name", "artists", "reason"]],
                                 hide_index=True, width="stretch")
                else:
                    ex = eng.nearest_filtered(space, eng.target_query(mood_target(pl.moods), space))
                    if ex:
                        st.markdown(f"Example: **{ex['track_name']}** by {ex['artists'].replace(';', ', ')}: "
                                    f"{ex['reason']}")

    elif mode == "Song":
        df = eng.df
        query = st.text_input("Song", value="Nickelback", key="seed_query", placeholder="song or artist",
                              label_visibility="collapsed")
        res = song_search().search(query)
        if res.kind == "suggest":
            st.caption(f"No exact match for “{query.strip()}”. Did you mean:")
        elif res.kind in ("popular", "empty"):
            st.caption("No match. Popular songs:" if res.kind == "popular" else "Popular songs:")
        choice = st.selectbox("Pick", res.rows, key=f"seed_choice_{query}", label_visibility="collapsed",
                              format_func=lambda i: f"{df.at[i, 'track_name']} · {df.at[i, 'artists'].replace(';', ', ')}")
        spl = eng.build(seed_idx=int(choice), space=space)
        fam = df.at[choice, "genre_family"]
        share = float((spl.picks.genre_family == fam).mean())
        st.subheader(f"Like “{df.at[choice, 'track_name']}”")
        sub(f"{share:.0%} same genre family ({fam})")
        table(spl, details)

    else:
        taste_test()

# ---------------------------------------------------------------------------- How it works
with tab_how:
    for title, body in [
        ("1. Read the mood", "Your words are matched to six mood descriptions."),
        ("2. Set a target sound", "Each mood has target energy, positivity, tempo and more."),
        ("3. Find close songs", "The nearest of 81,206 songs to that target."),
        ("4. Clean up", "No comedy, max 2 per artist, mixed moods fit both parts."),
    ]:
        st.markdown(f'<div class="vc-step"><b>{title}</b><br>{body}</div>', unsafe_allow_html=True)
    st.write("")
    c1, c2 = st.columns(2)
    c1.markdown("**Words → mood**\n\nKeywords *vs* a sentence model")
    c2.markdown("**Song similarity**\n\nRaw features *vs* neural-net fingerprints")

    with st.expander("Details"):
        st.markdown(
            "- Duplicates removed before splitting (113,999 → 81,206 songs), 12 genre families.\n"
            "- Artist-holdout split: test artists are never seen in training.\n"
            "- Logistic regression = genre reference only.\n"
            "- Small neural net 9 → 128 → 64 → 12; the 64-unit layer is the fingerprint.\n"
            "- Sentence model: all-MiniLM-L6-v2. Text is never compared with audio directly.\n"
            "- Metrics kept separate: mood fit (consistency check only), artist diversity, genre relevance, "
            "plus a blind taste test.")
        c1, c2 = st.columns(2)
        for col, img, cap in ((c1, "confusion_logreg.png", "Logistic regression"),
                              (c2, "confusion_mlp.png", "Neural net")):
            if (RES / img).exists():
                col.image(str(RES / img), caption=cap)

# ---------------------------------------------------------------------------- About
with tab_about:
    def load(name):
        try:
            return pd.read_csv(RES / name)
        except Exception:
            return None

    seeds, prompts = load("eval_final_seed_songs.csv"), load("eval_final_prompts.csv")
    c1, c2, c3 = st.columns(3)
    c1.metric("Songs", "81,206")
    if seeds is not None:
        g = seeds.groupby("method").seed_genre_relevance.mean()
        c2.metric("Genre match", f"{g['KNN, learned']:.0%}", delta=f"{g['KNN, learned'] - g['KNN, raw']:+.1%} vs raw",
                  help="Share of picks in the seed song's genre family (learned fingerprints)")
    if prompts is not None:
        acc = prompts[prompts.space == "raw"].groupby("matcher").match_correct.sum()
        c3.metric("Final prompts", f"{acc['sentence']}/8 vs {acc['keyword']}/8", help="Sentence model vs keywords")
    st.markdown("- Fingerprints: slightly better genre match\n- Sentence model: handles slang, but mixed up "
                "“night” with sleep\n- Taste test: in progress")
    with st.expander("Full results"):
        for name in ["final_summary.md", "table_keyword_vs_sentence_final.md", "table_raw_vs_learned_final.md"]:
            if (RES / name).exists():
                st.markdown((RES / name).read_text())
                st.divider()
    st.caption("Team Dinosaurs · Anoushka Kancherla, Khushi Patel, Nishant Choday, Riaan Joshi · I 320D")
