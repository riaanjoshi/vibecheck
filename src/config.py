"""VibeCheck configuration: paths, seeds, genre families, moods, prompt sets.

Everything a reader might want to inspect (genre -> family mapping, mood targets and boxes,
mood descriptions, keyword lists, dev/final prompts) lives here as plain Python data.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

CLEAN_PATH = DATA_DIR / "tracks_clean.parquet"
SPLIT_PATH = DATA_DIR / "split_assignments.csv"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
LOGREG_PATH = MODELS_DIR / "logreg.pkl"
MLP_PATH = MODELS_DIR / "mlp.pt"
FINGERPRINT_PATH = MODELS_DIR / "fingerprints.npy"

SEED = 42
HF_DATASET = "maharshipandya/spotify-tracks-dataset"

# --------------------------------------------------------------------------------------
# Genre families (12). Names come from the progress report's confusion matrix:
# calm, edm_dance, electronic, folk_country, hiphop_rnb, jazz_blues, kids_misc, latin,
# metal, pop, rock, world. Every one of the 114 dataset genres is assigned exactly once.
# --------------------------------------------------------------------------------------
GENRE_FAMILIES = {
    "calm": ["ambient", "chill", "classical", "guitar", "new-age", "opera", "piano", "sleep", "study"],
    "edm_dance": ["chicago-house", "club", "dance", "deep-house", "detroit-techno", "edm", "garage",
                  "hardstyle", "house", "j-dance", "minimal-techno", "progressive-house", "techno", "trance"],
    "electronic": ["breakbeat", "drum-and-bass", "dub", "dubstep", "electro", "electronic", "idm",
                   "industrial", "trip-hop"],
    "folk_country": ["acoustic", "bluegrass", "country", "folk", "honky-tonk", "singer-songwriter", "songwriter"],
    "hiphop_rnb": ["disco", "funk", "gospel", "groove", "hip-hop", "r-n-b", "soul"],
    "jazz_blues": ["blues", "jazz"],
    "kids_misc": ["anime", "children", "comedy", "disney", "happy", "kids", "party", "romance", "sad", "show-tunes"],
    "latin": ["brazil", "forro", "latin", "latino", "mpb", "pagode", "reggaeton", "salsa", "samba",
              "sertanejo", "spanish", "tango"],
    "metal": ["black-metal", "death-metal", "grindcore", "hardcore", "heavy-metal", "metal", "metalcore"],
    "pop": ["cantopop", "indie-pop", "j-idol", "j-pop", "k-pop", "mandopop", "pop", "pop-film", "power-pop",
            "synth-pop"],
    "rock": ["alt-rock", "alternative", "emo", "goth", "grunge", "hard-rock", "indie", "j-rock",
             "psych-rock", "punk", "punk-rock", "rock", "rock-n-roll", "rockabilly"],
    "world": ["afrobeat", "british", "dancehall", "french", "german", "indian", "iranian", "malay", "reggae",
              "ska", "swedish", "turkish", "world-music"],
}
GENRE_TO_FAMILY = {g: fam for fam, genres in GENRE_FAMILIES.items() for g in genres}
FAMILIES = sorted(GENRE_FAMILIES)

# --------------------------------------------------------------------------------------
# Audio features (Step 3) and moods (Step 2)
# --------------------------------------------------------------------------------------
AUDIO_FEATURES = ["energy", "valence", "tempo", "danceability", "acousticness",
                  "instrumentalness", "loudness", "speechiness", "liveness"]

BOX_HALF_WIDTH = 0.15          # energy/valence box = target +/- 0.15 on each axis (clipped to [0, 1])
SPEECHINESS_MAX = 0.66         # comedy / spoken-word filter threshold
MAX_PER_ARTIST = 2
PLAYLIST_LEN = 20
N_CANDIDATES = 200


def _box(energy, valence, half=BOX_HALF_WIDTH):
    clip = lambda x: round(min(1.0, max(0.0, x)), 3)
    return {"energy": (clip(energy - half), clip(energy + half)),
            "valence": (clip(valence - half), clip(valence + half))}


# energy / valence (and hype's tempo) are the team's exact targets from the progress report.
# The other target features are filled in from each mood's written description (e.g. "mostly
# instrumental" -> high instrumentalness) so the target is a full point in audio-feature space.
# BOX is used ONLY for the energy/valence consistency check and the blend dual-box rule.
MOODS = {
    "focus": {
        "target": {"energy": 0.40, "valence": 0.45, "tempo": 110.0, "danceability": 0.50, "acousticness": 0.60,
                   "instrumentalness": 0.80, "loudness": -12.0, "speechiness": 0.04, "liveness": 0.11},
        "box": _box(0.40, 0.45),
        "description": ("Steady, mostly instrumental music for studying, reading or getting work done. "
                        "Nothing distracting, no big drops or shouting, just a calm, even groove that helps "
                        "me concentrate, stay productive and get into a deep work flow at my desk or in the library."),
    },
    "hype": {
        "target": {"energy": 0.88, "valence": 0.75, "tempo": 128.0, "danceability": 0.75, "acousticness": 0.05,
                   "instrumentalness": 0.02, "loudness": -4.5, "speechiness": 0.08, "liveness": 0.15},
        "box": _box(0.88, 0.75),
        "description": ("Loud, upbeat, danceable songs for the gym or a party. High energy bangers that get me "
                        "pumped up and excited, perfect for a workout, a party, warming up before a big event, "
                        "or strutting around feeling confident and unstoppable."),
    },
    "chill": {
        "target": {"energy": 0.40, "valence": 0.70, "tempo": 100.0, "danceability": 0.60, "acousticness": 0.70,
                   "instrumentalness": 0.05, "loudness": -9.0, "speechiness": 0.04, "liveness": 0.12},
        "box": _box(0.40, 0.70),
        "description": ("Relaxed, warm, acoustic songs for a lazy day. Mellow, easygoing and cozy music for "
                        "hanging out at home, a slow sunny afternoon, gray weather spent indoors with a warm drink, "
                        "or just unwinding and taking it easy without a care."),
    },
    "sad": {
        "target": {"energy": 0.30, "valence": 0.15, "tempo": 80.0, "danceability": 0.40, "acousticness": 0.65,
                   "instrumentalness": 0.05, "loudness": -11.0, "speechiness": 0.04, "liveness": 0.11},
        "box": _box(0.30, 0.15),
        "description": ("Slow, minor-key songs for a breakup. Heartbroken, lonely and melancholy music for when "
                        "I'm missing someone, feeling down, crying, or need to sit with my feelings and let "
                        "myself be sad for a while."),
    },
    "sleep": {
        "target": {"energy": 0.10, "valence": 0.25, "tempo": 70.0, "danceability": 0.30, "acousticness": 0.92,
                   "instrumentalness": 0.85, "loudness": -24.0, "speechiness": 0.04, "liveness": 0.10},
        "box": _box(0.10, 0.25),
        "description": ("Very soft, acoustic, instrumental music for falling asleep. Quiet, gentle, peaceful "
                        "sounds for lying in bed at night with the lights off, drifting off, resting, "
                        "meditating, or calming down completely before sleep."),
    },
    "angry": {
        "target": {"energy": 0.92, "valence": 0.20, "tempo": 140.0, "danceability": 0.40, "acousticness": 0.01,
                   "instrumentalness": 0.05, "loudness": -4.0, "speechiness": 0.10, "liveness": 0.20},
        "box": _box(0.92, 0.20),
        "description": ("Loud, intense, dark songs to vent. Aggressive, heavy music for when I'm angry, "
                        "frustrated, irritated or furious and want to scream, rage, smash something, or let "
                        "out all my stress and irritation."),
    },
}
MOOD_NAMES = list(MOODS)

# --------------------------------------------------------------------------------------
# Text matchers (Step 7)
# --------------------------------------------------------------------------------------
SENTENCE_MODEL = "all-MiniLM-L6-v2"
BLEND_MARGIN = 0.02            # whole prompt: top-2 mood similarities within this margin -> blend (tuned on DEV; spec example 0.05)
CLAUSE_MIN_GAP = 0.05          # a clause ("chill" | "focused") counts toward a blend only if its top mood leads by > this
CLAUSE_SPLIT = r"\s*(?:,|\bbut\b|\band\b|\byet\b|\bwhile\b)\s*"
BLEND_MIN_PER_PART = 8         # a blend playlist needs >= 8 of 20 picks inside EACH mood's box
BOX_RELAX_STEP = 0.025         # widen boxes by this much per step if the catalog can't fill them
BOX_RELAX_MAX_STEPS = 6

# Keyword baseline: plain words/phrases per mood (matched as whole words, case-insensitive).
MOOD_KEYWORDS = {
    "focus": ["focus", "focused", "study", "studying", "concentrate", "concentration", "homework", "productive",
              "reading", "exam", "essay", "coding", "work"],
    "hype": ["hype", "hyped", "pumped", "gym", "workout", "party", "dance", "dancing", "lift", "lifting",
             "running", "upbeat", "excited", "leg day"],
    "chill": ["chill", "chilling", "relax", "relaxed", "relaxing", "mellow", "calm", "lazy", "cozy", "laid back",
              "sunday", "easygoing"],
    "sad": ["sad", "breakup", "heartbroken", "cry", "crying", "lonely", "depressed", "miss", "missing",
            "melancholy", "upset", "down"],
    "sleep": ["sleep", "asleep", "sleepy", "bedtime", "nap", "insomnia", "lullaby"],
    "angry": ["angry", "mad", "rage", "furious", "scream", "pissed", "hate", "vent", "frustrated"],
}

# --------------------------------------------------------------------------------------
# Prompt sets (Step 9). Labels were written BEFORE either matcher was built.
# "label" = the mood(s) a person would expect; "accept" = other moods also counted as correct.
# A two-mood label means a blend: the matcher must return exactly those two moods.
# --------------------------------------------------------------------------------------
DEV_PROMPTS = [
    {"prompt": "chill but focused", "label": ["chill", "focus"]},
    {"prompt": "hype me up for leg day at the gym", "label": ["hype"]},
    {"prompt": "sad songs for after a breakup", "label": ["sad"]},
    {"prompt": "help me fall asleep", "label": ["sleep"]},
    {"prompt": "so angry I want to scream", "label": ["angry"]},
    {"prompt": "deep focus for studying for my exam", "label": ["focus"]},
    # the four keyword misses named in the progress report
    {"prompt": "pregame before the football game", "label": ["hype"]},
    {"prompt": "stuck in traffic and annoyed", "label": ["angry"]},
    {"prompt": "rainy day in my dorm", "label": ["chill"], "accept": ["sad"]},
    {"prompt": "main character energy walking to class", "label": ["hype"], "accept": ["chill"]},
]

# LOCKED until Step 11: evaluate.py refuses to run these while FINAL_EVAL_UNLOCKED is False.
FINAL_EVAL_UNLOCKED = True   # unlocked in Step 11 (final evaluation), 2026-12-01
FINAL_PROMPTS = [
    {"prompt": "late night coding session, need to concentrate", "label": ["focus"]},
    {"prompt": "getting ready for a night out with my friends", "label": ["hype"]},
    {"prompt": "lazy beach afternoon with a cold drink", "label": ["chill"]},
    {"prompt": "missing someone who moved away", "label": ["sad"]},
    {"prompt": "can't sleep, need something soothing at 2am", "label": ["sleep"]},
    {"prompt": "furious after losing the championship", "label": ["angry"]},
    {"prompt": "mellow but productive afternoon at the library", "label": ["chill", "focus"]},
    {"prompt": "melancholy and sleepy on a cold night", "label": ["sad", "sleep"]},
]

# --------------------------------------------------------------------------------------
# Deployment
# --------------------------------------------------------------------------------------
# Public URL of the deployed app (Streamlit Community Cloud). Set once it is live; the QR codes use it.
APP_URL = "https://vibecheck-12345.streamlit.app"
# Private Hugging Face repo holding the precomputed data/models (they are kept out of GitHub).
# The app downloads them on first start if they are missing (src/artifacts.py).
ARTIFACTS_REPO = "rianjosh/vibecheck-artifacts"
TASTE_TEST_PARAM = "start=taste-test"
