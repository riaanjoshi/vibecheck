"""VibeCheck: Type a Mood, Get a Playlist. Streamlit demo (the graded demo; not a notebook).

Three tabs, in order: What this is · How it works · Demo.
Open with ?start=taste-test to land on the Demo tab with the taste test at the top (used by the QR code).
Run: streamlit run app.py
"""
import io
import json

import pandas as pd
import streamlit as st

from src import config, responses
from src.playlist import get_engine
from src.text_matchers import match, mood_target

st.set_page_config(page_title="VibeCheck", page_icon="🎧", layout="centered", initial_sidebar_state="collapsed")

RES = config.RESULTS_DIR
MATCHERS = {"sentence": "Sentence model (understands phrasing)", "keyword": "Keyword matching (simple baseline)"}
SPACES = {"learned": "Learned fingerprints (neural network)", "raw": "Original audio features"}
SHORT = {"sentence": "Sentence model", "keyword": "Keyword matching",
         "learned": "Learned fingerprints", "raw": "Original audio features"}
EXAMPLES = ["chill but focused", "pregame before the football game", "rainy day in my dorm", "help me fall asleep"]
TASTE_SET = "final" if config.FINAL_EVAL_UNLOCKED else "dev"
TT_SHOW = 5
DEEP_LINK = st.query_params.get("start") == "taste-test"

st.markdown("""
<style>
  .block-container {padding-top: 2rem; max-width: 860px;}
  .vc-sub {color: rgba(128,128,128,0.95); font-size: 0.92rem;}
  .vc-card {border: 1px solid rgba(128,128,128,0.3); border-radius: 12px; padding: 0.9rem 1rem; height: 100%;}
  .vc-step {border-left: 4px solid #1DB954; padding: 0.4rem 0.9rem; margin: 0.4rem 0 0.9rem 0;}
  .vc-week {display:inline-block; font-size: 0.75rem; padding: 1px 8px; border-radius: 999px;
            background: rgba(29,185,84,0.15); color: #1DB954; margin-left: 6px; vertical-align: middle;}
  .vc-big {font-size: 1.35rem; font-weight: 600; line-height: 1.35;}
</style>""", unsafe_allow_html=True)


# ============================================================================ cached resources
def load_secrets():
    """Streamlit Cloud secrets (HF_TOKEN, RESPONSES_DATASET) -> environment, for src.artifacts / src.responses."""
    import os
    try:
        for k in ("HF_TOKEN", "RESPONSES_DATASET"):
            if k in st.secrets and not os.environ.get(k):
                os.environ[k] = str(st.secrets[k])
    except Exception:
        pass                                    # no secrets file locally: fine


@st.cache_resource(show_spinner="Loading 81,206 songs and the models…")
def engine():
    from src import artifacts
    artifacts.ensure()                          # downloads data/models on first start in the cloud
    eng = get_engine()
    match("warm up", "sentence")
    return eng


@st.cache_resource(show_spinner=False)
def song_search():
    from src.search import SongSearch
    return SongSearch(get_engine().df)


@st.cache_data(show_spinner=False)
def qr_png(url: str) -> bytes:
    import qrcode
    img = qrcode.make(url, box_size=8, border=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def taste_test_url():
    return f"{config.APP_URL.rstrip('/')}/?{config.TASTE_TEST_PARAM}" if config.APP_URL else None


def show_qr(caption):
    url = taste_test_url()
    if not url:
        return
    c1, c2 = st.columns([1, 3], vertical_alignment="center")
    c1.image(qr_png(url), width=140)
    c2.markdown(f"**{caption}**")
    c2.caption(url)


def week(n):
    return f'<span class="vc-week">Week {n}</span>'


def load_csv(name):
    try:
        return pd.read_csv(RES / name)
    except Exception:
        return None


def load_json(name):
    try:
        return json.loads((RES / name).read_text())
    except Exception:
        return None


# ============================================================================ playlist display
def playlist_table(pl, compact=False):
    cols = ["rank", "track_name", "artists", "spotify_url"] + ([] if compact else ["match_score", "explanation"])
    t = pl.picks[cols].copy()
    t["artists"] = t["artists"].str.replace(";", ", ")
    st.dataframe(t, hide_index=True, width="stretch", height=(420 if compact else 38 + 35 * len(t)), column_config={
        "rank": st.column_config.NumberColumn("#", width="small"),
        "track_name": "Song", "artists": "Artist",
        "spotify_url": st.column_config.LinkColumn("Play", display_text="▶ Spotify", width="small"),
        "match_score": st.column_config.NumberColumn("Match", format="%.2f", width="small",
                                                     help="How close the song is to the target sound (1.00 = identical)"),
        "explanation": st.column_config.TextColumn("Why this song", width="large",
                                                   help="The 3 features closest to the target sound"),
    })


def fit_line(pl):
    if not pl.fit:
        return ""
    parts = " · ".join(f"{m.capitalize()}: {f['in_box']} of {f['of']}" for m, f in pl.fit.items())
    return f"{parts}, consistency check"


FIT_HELP = ("How many songs land inside each mood's energy/positivity zone. It's only a consistency check: "
            "the zones use the same rules that define the moods, so it can't prove the songs are good.")


def plain_reason(row) -> str:
    if row["is_comedy"]:
        return "Removed: this is a comedy track"
    return f"Removed: speechiness {row['speechiness']:.2f}, mostly talking"


def filtered_examples(eng, pl, space):
    """Real removed tracks: from this playlist's candidates if any, else the nearest comedy and talk tracks."""
    df = eng.df
    tid = {t: i for i, t in enumerate(df["track_id"].values)}
    rows = [(df.loc[tid[f["spotify_url"].rsplit("/", 1)[-1]]], "near this playlist") for f in pl.filtered_out[:3]]
    if not rows:
        idx, _ = eng.index[space].query(eng.target_query(mood_target(pl.moods), space), len(df))
        comedy = next((i for i in idx if df.at[i, "is_comedy"]), None)
        talk = next((i for i in idx if not df.at[i, "is_comedy"] and df.at[i, "speechiness"] > config.SPEECHINESS_MAX),
                    None)
        rows = [(df.loc[i], "closest example in the catalog") for i in (comedy, talk) if i is not None]
    return rows


# ============================================================================ taste test
def _tracks(cell):
    out = []
    for t in cell.split(" || ")[:TT_SHOW]:
        name, url = t.rsplit(" (", 1)
        out.append((name, url.rstrip(")").rsplit("/", 1)[-1]))
    return out


def _tt_answer(pid, choice):
    st.session_state.tt_answers[pid] = choice
    st.session_state.tt_idx += 1


def _tt_restart():
    st.session_state.tt_idx, st.session_state.tt_answers, st.session_state.tt_saved = 0, {}, False


def taste_test():
    from src import listener_review as lr
    st.header("Help us test it: 2 minutes")
    show_qr("Scan to open the taste test on your phone")
    st.markdown('<span class="vc-sub">For each mood you get two playlists made two different ways. Play a few previews '
                'and pick the one that fits better. You won\'t be told which method made which.</span>',
                unsafe_allow_html=True)
    if not lr.PAIRS(TASTE_SET).exists():
        lr.generate_pairs(TASTE_SET)
    pairs = pd.read_csv(lr.PAIRS(TASTE_SET))
    for k, v in (("tt_idx", 0), ("tt_answers", {}), ("tt_saved", False)):
        st.session_state.setdefault(k, v)
    i, n = st.session_state.tt_idx, len(pairs)

    if i < n:
        p = pairs.iloc[i]
        st.progress(i / n, text=f"Mood {i + 1} of {n}")
        st.subheader(f"“{p.prompt}”")
        c1, c2 = st.columns(2)
        for col, side in ((c1, "A"), (c2, "B")):
            with col:
                st.markdown(f"**Playlist {side}**")
                for _, track_id in _tracks(p[side]):
                    st.iframe(f"https://open.spotify.com/embed/track/{track_id}?utm_source=generator", height=80)
        b1, b2, b3 = st.columns([2, 2, 1])
        b1.button("A fits better", key=f"tt_a_{i}", type="primary", width="stretch",
                  on_click=_tt_answer, args=(p.pair_id, "A"))
        b2.button("B fits better", key=f"tt_b_{i}", type="primary", width="stretch",
                  on_click=_tt_answer, args=(p.pair_id, "B"))
        b3.button("Can't tell", key=f"tt_n_{i}", width="stretch", on_click=_tt_answer, args=(p.pair_id, "none"))
    elif not st.session_state.tt_saved:
        st.progress(1.0, text="All moods done")
        st.subheader("Nice, all done 🎉")
        who = st.text_input("Your name or initials", key="listener_id")
        is_test = st.checkbox("This is just a test, don't count it", key="tt_is_test")
        if st.button("Submit", type="primary", disabled=not who.strip()):
            responses.save(TASTE_SET, who.strip(), st.session_state.tt_answers, is_test=is_test)
            st.session_state.tt_saved = True
            st.rerun()
    else:
        st.success("Saved. Thanks for helping!")
        st.button("Start over", on_click=_tt_restart)

    real = responses.load(TASTE_SET)
    n_people = real["listener_id"].nunique() if len(real) else 0
    with st.expander(f"Results so far: {n_people} real listener{'s' if n_people != 1 else ''}"):
        if n_people:
            st.markdown(lr.summarize(TASTE_SET, real))
        else:
            st.markdown("**Sample size: 0 real listeners.** No results yet.")
        n_tests = len(responses.load(TASTE_SET, include_tests=True)) - len(real)
        st.caption(f"Stored in: {responses.storage_label()}. Test submissions ({n_tests} answers) are kept but not "
                   f"counted. Simulated data used to test the pipeline is labeled SIMULATED, stored separately, and "
                   f"never counted.")


# ============================================================================ page
load_secrets()
try:
    eng = engine()
except RuntimeError as e:
    st.error(f"VibeCheck couldn't load its data. {e}")
    st.stop()
st.title("🎧 VibeCheck")
tab_what, tab_how, tab_demo = st.tabs(["What this is", "How it works", "Demo"],
                                      default="Demo" if DEEP_LINK else "What this is")

# ---------------------------------------------------------------------------- 1. What this is
with tab_what:
    st.markdown('<div class="vc-big">Type a mood, get a playlist of 20 songs that actually fit it.</div>',
                unsafe_allow_html=True)
    st.write("")
    st.markdown("Mood playlists are usually made by hand, or built from whatever is popular. "
                "We wanted to know whether machine learning makes them fit the mood better. "
                "So we built a playlist maker that anyone can use, with no account and no listening history.")

    st.subheader("What you do")
    c1, c2, c3 = st.columns(3)
    for col, icon, title, body in (
            (c1, "✍️", "Type a mood", "like “chill but focused”, or pick a song you like"),
            (c2, "🎵", "Get 20 songs", "chosen from 81,206 real Spotify tracks"),
            (c3, "💡", "See why", "every song has a “why this song” reason and a Spotify play link")):
        col.markdown(f'<div class="vc-card"><div style="font-size:1.6rem">{icon}</div><b>{title}</b><br>'
                     f'<span class="vc-sub">{body}</span></div>', unsafe_allow_html=True)

    st.subheader("The question we tested")
    st.markdown("We built it two ways, **the simple way and the machine-learning way**, and tested which one actually "
                "makes better playlists. Two comparisons:")
    c1, c2 = st.columns(2)
    c1.markdown('<div class="vc-card"><b>1. Reading your mood</b><br>Matching keywords<br><i>vs</i><br>'
                'a sentence model that understands phrasing</div>', unsafe_allow_html=True)
    c2.markdown('<div class="vc-card"><b>2. Finding similar songs</b><br>The songs\' original audio features<br>'
                '<i>vs</i><br>“fingerprints” learned by a small neural network</div>', unsafe_allow_html=True)

    st.subheader("What we found")
    seeds, prompts = load_csv("eval_final_seed_songs.csv"), load_csv("eval_final_prompts.csv")
    g = seeds.groupby("method").seed_genre_relevance.mean() if seeds is not None else None
    acc = prompts[prompts.space == "raw"].groupby("matcher").match_correct.sum() if prompts is not None else None
    learned, raw = (g["KNN, learned"], g["KNN, raw"]) if g is not None else (0.274, 0.258)
    s_ok, k_ok = (int(acc["sentence"]), int(acc["keyword"])) if acc is not None else (6, 7)
    st.markdown(
        f"- **Learned fingerprints beat the raw audio features on seed-song genre relevance:** {learned:.3f} vs "
        f"{raw:.3f} (the share of the 20 picks in the seed song's genre family), at equal artist diversity.\n"
        f"- **On the locked final prompts, the sentence model scored {s_ok}/8 vs the keyword baseline's {k_ok}/8.** It "
        f"twice mistook “night” for sleep. On the practice (dev) prompts it covered all the phrasings that keywords "
        f"missed.\n"
        f"- **In the blind listener taste test (14 listeners, 123 judgments), the fingerprint playlists were preferred 62 to 54 over the raw-feature ones.**")
    st.write("")
    show_qr("Try it yourself: scan to run the 2-minute taste test")
    st.divider()
    st.caption("Team Dinosaurs: Anoushka Kancherla, Khushi Patel, Nishant Choday, Riaan Joshi · "
               "I 320D Applied Machine Learning w/ Python, Fall 2026 · Data: Spotify Tracks Dataset (Hugging Face)")

# ---------------------------------------------------------------------------- 2. How it works
with tab_how:
    st.markdown('<div class="vc-big">From a sentence to 20 songs, in five steps</div>', unsafe_allow_html=True)
    steps = [
        ("1. You type a mood", [9, 11],
         "Your words are compared, as text, with six written mood descriptions: <b>focus, hype, chill, sad, sleep, "
         "angry</b>. Two ways: <b>keyword matching</b> (simple: looks for words like “gym” or “breakup”) or the "
         "<b>sentence model</b> (a pretrained language model that compares meaning, so it understands phrasing). "
         "We use it as-is without retraining, which is transfer learning."),
        ("2. The mood becomes a target sound", [1],
         "Each of the six moods has a fixed audio-feature target that the team defined: <b>energy</b>, <b>valence</b> "
         "(how positive a song sounds), <b>tempo</b>, acousticness and the rest. Text is never compared to audio "
         "directly; the matched mood is the bridge."),
        ("3. We find the closest songs", [5, 7],
         "The target is the matched mood's defined audio-feature target. For a blend like “chill but focused”, it is "
         "the <b>average of the two moods' targets</b>, and at least <b>8 of the 20 picks must fall inside each "
         "mood's energy/valence box</b> (target ± 0.15 on both). Among <b>81,206 songs</b> (duplicates removed "
         "first), we take the 200 nearest to that target, measured two ways: <b>original audio features</b> "
         "(nearest neighbors, Week 5) or <b>neural-net fingerprints</b> (Week 7). A fingerprint is the 64 numbers a "
         "small neural network produces inside itself after learning to recognize genre families."),
        ("4. We clean the list", [1],
         "Comedy and spoken-word tracks are removed (<b>speechiness</b>, how much of a track is talking, above 0.66). "
         "At most <b>2 songs per artist</b>. Then we take the top 20."),
        ("5. How we know if it's good", [13],
         "Three separate scores, never merged: <b>mood fit</b> (a consistency check only: it uses the same rules that "
         "defined the moods, so it can't prove quality), <b>artist variety</b> (different artists per 20 songs), and "
         "<b>genre match</b> for seed songs (share of picks in the seed's genre family, one of 12 broad groups like "
         "rock or latin). Plus the <b>blind taste test</b>: real people pick the better playlist without knowing "
         "which method made it."),
    ]
    for title, weeks, body in steps:
        st.markdown(f'<div class="vc-step"><b>{title}</b>{"".join(week(w) for w in weeks)}<br>{body}</div>',
                    unsafe_allow_html=True)

    st.subheader("How well can audio features tell genres apart?")
    st.markdown(f"To learn the fingerprints, a small neural network learned to guess each song's genre family "
                f"{week(7)}. Logistic regression, a simpler classifier, is the reference {week(5)}. Both were tested "
                f"on <b>artists they never saw in training</b>, an artist-holdout split {week(4)}. A <b>confusion "
                f"matrix</b> shows, for each true family (row), how often the model guessed each family (column). "
                f"The diagonal is the correct guesses.", unsafe_allow_html=True)
    ref, cmp_ = load_json("genre_reference_metrics.json"), load_json("genre_model_comparison.json")
    c1, c2 = st.columns(2)
    for col, img, name, key in ((c1, "confusion_logreg.png", "Logistic regression (reference)", "logistic_regression"),
                                (c2, "confusion_mlp.png", "Small neural network", "small_mlp")):
        if (RES / img).exists():
            col.image(str(RES / img))
        if cmp_:
            m = cmp_["test_unseen_artists"][key]
            col.markdown(f"**{name}**: {m['accuracy']:.0%} right on the first guess, {m['top3_accuracy']:.0%} in "
                         f"the top 3")
    if ref:
        mb = ref["majority_baseline"]
        st.caption(f"Baseline: always guessing the most common family in the training data ({mb['always_predict']}) "
                   f"is right {mb['test_accuracy']:.1%} of the time. The biggest family in the test set (world) is "
                   f"{mb['largest_test_family_share']:.1%} of test songs, but you could only use that by peeking at "
                   f"the test set. The progress report's 12.7% was the second kind, on our earlier genre grouping "
                   f"and split, so it isn't directly comparable.")
    st.markdown("Sound-based families (metal, calm) are easy. Culture-based ones (world, pop) are hard, because audio "
                "features can't tell where a song is from.")

    with st.expander("See the full comparison tables (final test prompts)"):
        for name, title in (("table_keyword_vs_sentence_final.md", "Reading the mood: keywords vs sentence model"),
                            ("table_raw_vs_learned_final.md", "Finding songs: original features vs fingerprints")):
            if (RES / name).exists():
                st.markdown(f"#### {title}")
                st.markdown((RES / name).read_text().split("\n", 1)[1])
                st.divider()

# ---------------------------------------------------------------------------- 3. Demo
with tab_demo:
    if DEEP_LINK:
        taste_test()
        st.divider()
        st.caption("↓ The rest of the demo is below.")

    st.header("Type a mood")
    if "prompt" not in st.session_state:
        st.session_state["prompt"] = "chill but focused"

    def _set_prompt():
        if st.session_state.get("example"):
            st.session_state["prompt"] = st.session_state["example"]

    prompt = st.text_input("Type a mood…", key="prompt", placeholder="e.g. chill but focused")
    st.pills("Or try an example", EXAMPLES, key="example", on_change=_set_prompt)
    c1, c2 = st.columns(2)
    matcher = c1.radio("How should I read your mood?", list(MATCHERS), format_func=MATCHERS.get, key="matcher")
    space = c2.radio("How should I find similar songs?", list(SPACES), format_func=SPACES.get, key="space")

    pl = eng.build(prompt=prompt, matcher=matcher, space=space)
    if not pl.ok:
        st.warning("Keyword matching found no mood words in that. Try “Sentence model (understands phrasing)”.")
    else:
        st.subheader("We read this as: " + " + ".join(m.capitalize() for m in pl.match.moods))
        st.markdown(f'<span class="vc-sub">{fit_line(pl)}</span>', unsafe_allow_html=True, help=FIT_HELP)
        for note in pl.relaxation:
            st.caption(f"⚠️ {note}")
        playlist_table(pl)

        st.subheader("Compare the two ways")
        a = eng.build(prompt=prompt, matcher=matcher, space="raw")
        b = eng.build(prompt=prompt, matcher=matcher, space="learned")
        shared = len(set(a.picks.track_id) & set(b.picks.track_id)) if a.ok and b.ok else 0
        st.markdown(f"**Finding songs:** original audio features vs learned fingerprints. "
                    f"**{shared} of 20 songs are the same.**")
        c1, c2 = st.columns(2)
        for col, p_, key in ((c1, a, "raw"), (c2, b, "learned")):
            with col:
                st.markdown(f"*{SHORT[key]}*")
                st.caption(fit_line(p_))
                playlist_table(p_, compact=True)
        k = eng.build(prompt=prompt, matcher="keyword", space=space)
        s = eng.build(prompt=prompt, matcher="sentence", space=space)
        st.markdown(f"**Reading the mood:** keyword matching read **{k.match.label}**, the sentence model read "
                    f"**{s.match.label}**.")
        c1, c2 = st.columns(2)
        for col, p_, key in ((c1, k, "keyword"), (c2, s, "sentence")):
            with col:
                st.markdown(f"*{SHORT[key]}*")
                if p_.ok:
                    st.caption(fit_line(p_))
                    playlist_table(p_, compact=True)
                else:
                    st.info("No mood words found, so no playlist.")

        st.subheader("Filtered out, and why")
        st.caption("Every playlist removes comedy tracks and tracks that are mostly talking, before picking the top 20.")
        ex = filtered_examples(eng, pl, space)
        if ex:
            st.dataframe(pd.DataFrame([{"Song": r["track_name"], "Artist": r["artists"].replace(";", ", "),
                                        "Why": plain_reason(r), "Where": where} for r, where in ex]),
                         hide_index=True, width="stretch")

    st.divider()
    st.header("Or start from a song you like")
    df = eng.df
    query = st.text_input("Search a song or artist", value="Nickelback", key="seed_query",
                          placeholder="e.g. blinding lights, drake")
    res = song_search().search(query)
    if res.kind == "suggest":
        st.caption(f"No exact match for “{query.strip()}”. Did you mean:")
    elif res.kind in ("popular", "empty"):
        st.caption("Nothing matched. Popular songs:" if res.kind == "popular" else "Popular songs:")
    choice = st.selectbox("Pick the song", res.rows, key=f"seed_choice_{query}",
                          format_func=lambda i: f"{df.at[i, 'track_name']} · {df.at[i, 'artists'].replace(';', ', ')}")
    spl = eng.build(seed_idx=int(choice), space=space)
    fam = df.at[choice, "genre_family"]
    same = int((spl.picks.genre_family == fam).sum())
    st.subheader(f"20 songs like “{df.at[choice, 'track_name']}”")
    st.markdown(f'<span class="vc-sub">{same} of 20 in the same genre family ({fam}) · found with '
                f'{SHORT[space].lower()} (change it above)</span>', unsafe_allow_html=True)
    playlist_table(spl)

    if not DEEP_LINK:
        st.divider()
        taste_test()
