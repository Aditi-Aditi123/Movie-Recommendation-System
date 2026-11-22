"""
Movie Recommender System - Movie Recommender Website (Streamlit)
Uses the real MovieLens 100K dataset from the 'ml-100k' folder.

Run:  streamlit run app.py
"""

import html
import os
import re

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE, "ml-100k")
MIN_RATINGS = 20  # ignore movies with fewer ratings when finding similar movies
SHRINK = 10       # pulls scores of rarely rated movies towards the average

GENRES = [
    "unknown", "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]
GENRE_COLORS = {
    "Action": "#E5484D", "Adventure": "#F08A24", "Animation": "#2DA8E0",
    "Children": "#F2C230", "Comedy": "#EC4899", "Crime": "#7C5CC4",
    "Documentary": "#5FA06A", "Drama": "#B4285F", "Fantasy": "#9F6BF0",
    "Film-Noir": "#4B5268", "Horror": "#8E2B2B", "Musical": "#D49A2A",
    "Mystery": "#2E8C93", "Romance": "#F0607F", "Sci-Fi": "#12B5AE",
    "Thriller": "#4F6FD0", "War": "#7C7A3E", "Western": "#B9803F",
    "Unknown": "#6B6785",
}
GENRE_EMOJI = {
    "Action": "💥", "Adventure": "🧭", "Animation": "✨", "Children": "🧸",
    "Comedy": "😂", "Crime": "🕵️", "Documentary": "🎞️", "Drama": "🎭",
    "Fantasy": "🐉", "Film-Noir": "🌫️", "Horror": "👻", "Musical": "🎵",
    "Mystery": "🔍", "Romance": "💖", "Sci-Fi": "🚀", "Thriller": "⚡",
    "War": "🎖️", "Western": "🤠", "Unknown": "🎬",
}

st.set_page_config(page_title="Movie Recommender System", page_icon="🎬", layout="wide")

BRAND_ICON = (
    "data:image/svg+xml;utf8,"
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>"
    "<rect x='3' y='12' width='26' height='17' rx='3' fill='%238B5CF6'/>"
    "<path d='M3 12l3-7 5 2-3 7zM11 14l3-7 5 2-3 7zM19 14l3-7 5 2-3 7z' fill='%23F0488E'/>"
    "<path d='M13 17v8l7-4z' fill='white'/></svg>"
)

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
:root { --panel: rgba(255,255,255,.05); --line: rgba(255,255,255,.12); --text:#F4F1FF;
  --muted:#A99FCB; --purple:#8B5CF6; --pink:#F0488E; --gold:#F2B134; }
.stApp {
  background:
    radial-gradient(1100px 560px at 88% -8%, rgba(139,92,246,.38), transparent 60%),
    radial-gradient(800px 480px at 0% 35%, rgba(240,72,142,.12), transparent 60%),
    #0E0825;
  color: var(--text);
}
.stApp, .stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp button, .stApp input {
  font-family: 'Poppins', 'Segoe UI', system-ui, sans-serif;
}
header[data-testid="stHeader"], footer, #MainMenu { display: none !important; }
.block-container { padding: 0 0 3rem 0 !important; max-width: 100% !important; }

/* ---------- top navigation bar ---------- */
[data-baseweb="tab-list"] {
  position: sticky; top: 0; z-index: 100; display: flex; align-items: center; gap: 6px;
  padding: 12px max(1.5rem, calc((100vw - 1300px) / 2 + 2rem));
  background: rgba(14,8,37,.9); backdrop-filter: blur(12px);
  border-bottom: 1px solid var(--line);
}
[data-baseweb="tab-list"]::before {
  content: "Movie Recommender System"; margin-right: auto; color: #fff; font-weight: 800;
  font-size: 1.25rem; line-height: 34px; padding-left: 44px;
  background: url("__ICON__") no-repeat left center / 34px 34px;
}
[data-baseweb="tab-highlight"], [data-baseweb="tab-border"] { display: none; }
button[data-baseweb="tab"] {
  background: transparent; color: var(--muted); font-weight: 600; font-size: .95rem;
  padding: 8px 20px; border-radius: 999px; height: auto;
}
button[data-baseweb="tab"][aria-selected="true"] {
  background: linear-gradient(90deg, #7C3AED, #9B6BFF); color: #fff;
}
button[data-baseweb="tab"]:hover { color: #fff; }
[data-baseweb="tab-panel"] { max-width: 1300px; margin: 0 auto; padding: 1.3rem 2rem 3rem; }

/* ---------- hero ---------- */
.stApp .hero { position: relative; overflow: hidden; border-radius: 24px; padding: 40px 42px;
  min-height: 240px; border: 1px solid var(--line); margin-bottom: 18px;
  background: linear-gradient(120deg, rgba(124,58,237,.38), rgba(240,72,142,.12) 62%, rgba(14,8,37,.2)); }
.stApp .hero h1 { font-size: clamp(2rem, 4.2vw, 3.2rem); font-weight: 800; line-height: 1.1;
  margin: 0 0 14px 0; padding: 0; color: #fff; max-width: 640px; }
.stApp .hero .grad { background: linear-gradient(90deg, #FF4D8D, #A855F7);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.stApp .hero p { color: #D9D2F2; font-size: 1.05rem; max-width: 470px; margin: 0; }
.hero svg { position: absolute; right: 12px; bottom: -6px; height: 112%; }
@media (max-width: 820px) { .hero svg { display: none; } }

/* ---------- form panel ---------- */
[data-testid="stForm"] { background: var(--panel); border: 1px solid var(--line);
  border-radius: 22px; padding: 22px 26px; }
.sec-t { font-weight: 700; font-size: 1.15rem; color: #fff; margin: 0 0 6px 0; }
.sec-h { color: var(--muted); font-size: .88rem; margin: 0 0 10px 0; }
[data-baseweb="input"], [data-baseweb="select"] > div { border-radius: 12px !important; }

/* genre pills */
button[data-testid="stBaseButton-pills"], button[data-testid="stBaseButton-pillsActive"] {
  border-radius: 999px; font-weight: 500; }
button[data-testid="stBaseButton-pillsActive"] {
  background: linear-gradient(90deg, #6D3AEA, #8B5CF6); border-color: transparent; color: #fff; }
/* main call-to-action */
button[data-testid="stBaseButton-primaryFormSubmit"] {
  background: linear-gradient(90deg, #7C3AED, #F0488E); border: none; color: #fff;
  border-radius: 999px; padding: 10px 28px; font-weight: 600; font-size: 1rem; }
button[data-testid="stBaseButton-secondaryFormSubmit"] { border-radius: 999px; }

/* ---------- section headings ---------- */
.sec-row { display: flex; justify-content: space-between; align-items: baseline;
  margin: 26px 0 4px 0; }
.sec-row .l { font-weight: 700; font-size: 1.35rem; color: #fff; }
.sec-row .r { color: var(--muted); font-size: .88rem; }

/* ---------- movie cards ---------- */
.mv-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(190px, 1fr));
  gap: 16px; margin: 12px 0 6px 0; }
.mv-card { background: var(--panel); border: 1px solid var(--line); border-radius: 18px;
  overflow: hidden; display: flex; flex-direction: column; }
.mv-poster { position: relative; height: 150px; display: flex; align-items: center;
  justify-content: center; }
.mv-emoji { font-size: 3.4rem; filter: drop-shadow(0 6px 12px rgba(0,0,0,.35)); }
.mv-rank { position: absolute; top: 10px; left: 10px; background: rgba(14,8,37,.78); color: #fff;
  min-width: 26px; height: 26px; border-radius: 999px; display: flex; align-items: center;
  justify-content: center; font-weight: 700; font-size: .82rem; padding: 0 8px; }
.mv-year { position: absolute; left: 12px; bottom: 8px; font-weight: 800; font-size: 1.35rem;
  color: rgba(255,255,255,.92); text-shadow: 0 2px 8px rgba(0,0,0,.45); }
.mv-body { padding: 12px 14px 14px; display: flex; flex-direction: column; gap: 8px; flex: 1; }
.mv-title { font-weight: 700; font-size: 1rem; line-height: 1.25; color: #fff; }
.mv-meta { font-size: .8rem; color: var(--muted); display: flex; align-items: center;
  gap: 7px; flex-wrap: wrap; }
.mv-meta .dot { width: 3px; height: 3px; border-radius: 50%; background: var(--muted); }
.mv-meta .star { color: var(--gold); }
.mv-meta b { color: #fff; font-weight: 600; }
.mv-chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: auto; padding-top: 2px; }
.mv-chip { font-size: .72rem; padding: 3px 10px; border-radius: 999px; color: #E5DEFF;
  background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.08); }
.mv-chip.hit { background: var(--purple); border-color: transparent; color: #fff; }
.mv-bar { flex: 1; min-width: 40px; height: 6px; background: rgba(255,255,255,.1);
  border-radius: 999px; overflow: hidden; }
.mv-bar div { height: 100%; background: linear-gradient(90deg, #7C3AED, #F0488E); }

.empty { border: 1px dashed var(--line); border-radius: 16px; padding: 28px; text-align: center;
  margin-top: 14px; color: var(--muted); }
.empty b { display: block; color: #fff; font-size: 1.1rem; margin-bottom: 4px; }

/* ---------- rankings ---------- */
.stat-row { display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 14px 0 6px; }
.stat { background: var(--panel); border: 1px solid var(--line); border-radius: 16px;
  padding: 14px 18px; }
.stat b { display: block; font-size: 1.35rem; color: #fff; line-height: 1.3; }
.stat span { color: var(--muted); font-size: .85rem; }
.rk { display: flex; flex-direction: column; gap: 8px; margin: 12px 0; }
.rk-row { display: grid; grid-template-columns: 38px 1fr 118px; align-items: center; gap: 14px;
  background: var(--panel); border: 1px solid var(--line); border-radius: 14px; padding: 10px 16px; }
.rk-pos { width: 34px; height: 34px; border-radius: 50%; display: flex; align-items: center;
  justify-content: center; font-weight: 800; background: rgba(255,255,255,.1); color: #fff; }
.rk-pos.g1 { background: #F2B134; color: #2A1B00; }
.rk-pos.g2 { background: #CBCDD8; color: #1E2030; }
.rk-pos.g3 { background: #C77B4A; color: #fff; }
.rk-name { font-weight: 600; color: #fff; font-size: .98rem; }
.rk-name small { color: var(--muted); font-weight: 400; margin-left: 8px; }
.rk-bar { height: 8px; border-radius: 999px; background: rgba(255,255,255,.1); margin-top: 8px;
  overflow: hidden; }
.rk-bar div { height: 100%; border-radius: 999px; background: linear-gradient(90deg, #7C3AED, #F0488E); }
.rk-val { text-align: right; color: var(--muted); font-size: .78rem; }
.rk-val b { display: block; color: #fff; font-size: 1.1rem; }
@media (max-width: 700px) {
  .rk-row { grid-template-columns: 34px 1fr 84px; gap: 10px; }
  .stat-row { grid-template-columns: 1fr; }
  [data-baseweb="tab-panel"] { padding: 1rem 1rem 3rem; }
}
</style>
""".replace("__ICON__", BRAND_ICON)


def hero_art():
    """Small popcorn bucket + clapperboard illustration (inline SVG)."""
    n = 8
    stripes = []
    for k in range(n):
        xt1, xt2 = 70 + 160 * k / n, 70 + 160 * (k + 1) / n
        xb1, xb2 = 90 + 120 * k / n, 90 + 120 * (k + 1) / n
        color = "#E8364E" if k % 2 == 0 else "#F8F4FA"
        stripes.append(f'<polygon points="{xt1},112 {xt2},112 {xb2},258 {xb1},258" fill="{color}"/>')
    corn = "".join(
        f'<circle cx="{x}" cy="{y}" r="{r}" fill="#FFE7A3"/>'
        f'<circle cx="{x + 3}" cy="{y + 3}" r="{r * 0.45:.1f}" fill="#F2C466"/>'
        for x, y, r in [(80, 100, 18), (110, 82, 20), (145, 72, 22), (180, 80, 20), (212, 96, 19),
                        (96, 112, 14), (130, 100, 17), (165, 102, 17), (198, 112, 14), (150, 58, 15),
                        (118, 62, 13), (186, 62, 13)]
    )
    bars = "".join(
        f'<polygon points="{12 + 30 * k},0 {32 + 30 * k},0 {20 + 30 * k},34 {0 + 30 * k + 0},34" '
        f'fill="{"#F4F1FF" if k % 2 == 0 else "#241A4F"}"/>'
        for k in range(5)
    )
    return (
        '<svg viewBox="0 0 440 290" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        f'{"".join(stripes)}{corn}'
        '<g transform="translate(250 92) rotate(-11)">'
        '<rect x="0" y="40" width="150" height="112" rx="8" fill="#1C1440" stroke="#4A3A8C" stroke-width="2"/>'
        f'<g transform="translate(0 4)">{bars}</g>'
        '<rect x="0" y="0" width="150" height="38" rx="6" fill="none" stroke="#4A3A8C" stroke-width="2"/>'
        '<text x="18" y="96" fill="#C9B6FF" font-size="19" font-style="italic" font-family="cursive">Good</text>'
        '<text x="18" y="120" fill="#C9B6FF" font-size="19" font-style="italic" font-family="cursive">Movies Only</text>'
        '</g></svg>'
    )


# ----------------------------------------------------------------------------
# Data and model
# ----------------------------------------------------------------------------
def clean_title(t):
    """'Shawshank Redemption, The (1994)' -> 'The Shawshank Redemption'."""
    t = re.sub(r"\s*\(\d{4}\)\s*$", "", t)
    m = re.match(r"^(.*), (The|A|An)$", t)
    return f"{m.group(2)} {m.group(1)}" if m else t


@st.cache_resource(show_spinner="Loading data and building the model...")
def load_everything():
    ratings = pd.read_csv(
        os.path.join(DATA_DIR, "u.data"), sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    users = pd.read_csv(
        os.path.join(DATA_DIR, "u.user"), sep="|",
        names=["user_id", "age", "gender", "occupation", "zip_code"],
    )
    items = pd.read_csv(
        os.path.join(DATA_DIR, "u.item"), sep="|", encoding="latin-1", header=None,
        names=["item_id", "title", "release_date", "video_release_date", "imdb_url"] + GENRES,
    )
    ratings = ratings.drop_duplicates(subset=["user_id", "item_id"])

    user_ids = np.sort(ratings["user_id"].unique())
    item_ids = np.sort(items["item_id"].unique())
    u_idx = ratings["user_id"].map({u: k for k, u in enumerate(user_ids)}).values
    i_idx = ratings["item_id"].map({i: k for k, i in enumerate(item_ids)}).values

    matrix = np.zeros((len(user_ids), len(item_ids)))
    matrix[u_idx, i_idx] = ratings["rating"].values

    item_sim = cosine_similarity(matrix.T)
    np.fill_diagonal(item_sim, 0)
    counts = (matrix > 0).sum(axis=0)
    avg = matrix.sum(axis=0) / np.maximum(counts, 1)

    items = items.set_index("item_id").loc[item_ids].reset_index()
    titles = items["title"].values
    dup = items["title"].duplicated(keep=False).values
    labels = np.where(dup, items["title"] + " [id " + items["item_id"].astype(str) + "]", items["title"])

    release = pd.to_datetime(items["release_date"], format="%d-%b-%Y", errors="coerce")
    genre_matrix = items[GENRES].values.astype(bool)
    genre_text = np.array([
        ", ".join(g for g, flag in zip(GENRES, row) if flag and g != "unknown") or "Unknown"
        for row in genre_matrix
    ])
    prof = users.set_index("user_id").loc[user_ids]

    return dict(ratings=ratings, users=users, user_ids=user_ids, item_ids=item_ids,
                item_sim=item_sim, counts=counts, avg=avg, titles=titles,
                clean=np.array([clean_title(t) for t in titles]), labels=labels,
                release=release.values, genre_matrix=genre_matrix, genre_text=genre_text,
                ages=prof["age"].values, genders=prof["gender"].values,
                occs=prof["occupation"].values,
                r_u=u_idx, r_i=i_idx, r_v=ratings["rating"].values.astype(float))


def recommend_for_profile(M, age, gender, occupation, genres, match_all, n, sort_by):
    """Recommend movies for a new user described only by age, gender, occupation and genres.

    Every existing user gets a weight based on how similar they are to the new user
    (same occupation and gender count more, closer age counts more). Each movie is then
    scored by the weighted average of its ratings, pulled towards the overall average
    when only a few similar users rated it (so one lucky rating cannot win).
    """
    w_user = np.exp(-np.abs(M["ages"] - age) / 8) * (
        1 + 2.0 * (M["occs"] == occupation) + 1.0 * (M["genders"] == gender)
    )
    w = w_user[M["r_u"]]
    n_items = len(M["item_ids"])
    sum_w = np.bincount(M["r_i"], weights=w, minlength=n_items)
    sum_wr = np.bincount(M["r_i"], weights=w * M["r_v"], minlength=n_items)
    overall = sum_wr.sum() / sum_w.sum()
    avg = np.where(sum_w > 0, sum_wr / np.maximum(sum_w, 1e-9), overall)
    score = sum_w / (sum_w + SHRINK) * avg + SHRINK / (sum_w + SHRINK) * overall

    allowed = sum_w > 0
    if genres:
        cols = [GENRES.index(g) for g in genres]
        sel = M["genre_matrix"][:, cols]
        allowed &= sel.all(axis=1) if match_all else sel.any(axis=1)

    cand = np.where(allowed)[0]
    top = cand[np.argsort(score[cand])[::-1][:n]]
    df = pd.DataFrame({
        "Match rank": range(1, len(top) + 1),
        "Movie": M["clean"][top],
        "Release date": pd.to_datetime(M["release"][top]),
        "Genres": M["genre_text"][top],
        "Expected rating": np.round(score[top], 2),
        "Total ratings": M["counts"][top],
    })
    if sort_by == "Newest first":
        df = df.sort_values("Release date", ascending=False, na_position="last")
    elif sort_by == "Oldest first":
        df = df.sort_values("Release date", ascending=True, na_position="last")
    n_close = int(((M["occs"] == occupation) & (np.abs(M["ages"] - age) <= 5)).sum())
    return df.reset_index(drop=True), n_close


def similar_movies(M, i, n):
    sims = M["item_sim"][i].copy()
    sims[M["counts"] < MIN_RATINGS] = -np.inf
    sims[i] = -np.inf
    top = np.argsort(sims)[::-1][:n]
    return pd.DataFrame({
        "Movie": M["clean"][top],
        "Release date": pd.to_datetime(M["release"][top]),
        "Genres": M["genre_text"][top],
        "Similarity": sims[top],
    })


def build_ranking(M, rank_by, min_ratings, genre):
    """Rank every movie by its average rating (or by how many people rated it)."""
    df = pd.DataFrame({
        "Movie": M["clean"],
        "Year": pd.array(pd.to_datetime(M["release"]).year, dtype="Int64"),
        "Genres": M["genre_text"],
        "Average rating": np.round(M["avg"], 2),
        "Ratings": M["counts"],
    })
    keep = M["counts"] >= min_ratings
    if genre != "All genres":
        keep &= M["genre_matrix"][:, GENRES.index(genre)]
    df = df[keep]
    if rank_by == "Average rating":
        df = df.sort_values(["Average rating", "Ratings"], ascending=False)
    else:
        df = df.sort_values(["Ratings", "Average rating"], ascending=False)
    df = df.reset_index(drop=True)
    df.insert(0, "Rank", range(1, len(df) + 1))
    return df


# ----------------------------------------------------------------------------
# Small UI helpers
# ----------------------------------------------------------------------------
def fmt_date(v):
    ts = pd.to_datetime(v)
    return "Date unknown" if pd.isna(ts) else ts.strftime("%d %b %Y")


def mix(hex_color, amount=0.45, base=(14, 8, 37)):
    """Blend a colour towards the dark page colour."""
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
    return "#%02x%02x%02x" % tuple(int(c * (1 - amount) + d * amount) for c, d in zip((r, g, b), base))


def card_html(title, date, genre_text, meta_html, rank=None, highlight=(), rating_tip=""):
    genres = genre_text.split(", ")
    c1 = GENRE_COLORS.get(genres[0], "#6B6785")
    c2 = GENRE_COLORS.get(genres[1], mix(c1, 0.55)) if len(genres) > 1 else mix(c1, 0.55)
    ts = pd.to_datetime(date)
    year = "" if pd.isna(ts) else str(ts.year)
    badge = f'<span class="mv-rank">{rank}</span>' if rank else ""
    chips = "".join(
        f'<span class="mv-chip{" hit" if g in highlight else ""}">{html.escape(g)}</span>' for g in genres
    )
    return (
        '<div class="mv-card">'
        f'<div class="mv-poster" style="background:linear-gradient(150deg,{c1},{c2})">'
        f'{badge}<span class="mv-emoji">{GENRE_EMOJI.get(genres[0], "🎬")}</span>'
        f'<span class="mv-year">{year}</span></div>'
        '<div class="mv-body">'
        f'<div class="mv-title">{html.escape(title)}</div>'
        f'<div class="mv-meta" title="{html.escape(rating_tip)}">{meta_html}</div>'
        f'<div class="mv-chips">{chips}</div>'
        '</div></div>'
    )


def rating_meta(date, rating):
    return (f'<span>{html.escape(fmt_date(date))}</span><span class="dot"></span>'
            f'<span class="star">★</span><b>{rating:.1f}/5</b>')


def show_cards(cards):
    st.markdown('<div class="mv-grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def section(left, right=""):
    st.markdown(f'<div class="sec-row"><span class="l">{left}</span><span class="r">{right}</span></div>',
                unsafe_allow_html=True)


def segmented(label, options, key, default=None):
    """Segmented buttons when available, radio buttons on older Streamlit versions."""
    default = default or options[0]
    if hasattr(st, "segmented_control"):
        return st.segmented_control(label, options, default=default, key=key) or default
    return st.radio(label, options, horizontal=True, key=key)


def genre_picker():
    options = GENRES[1:]
    if hasattr(st, "pills"):
        return st.pills("Genres", options, selection_mode="multi", key="p_genres",
                        label_visibility="collapsed") or []
    return st.multiselect("Genres", options, key="p_genres", label_visibility="collapsed")


def reset_profile():
    st.session_state["p_age"] = 25
    st.session_state["p_gender"] = "Male"
    st.session_state["p_occ"] = "student"
    st.session_state["p_genres"] = []


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
st.markdown(STYLE, unsafe_allow_html=True)

if not os.path.isdir(DATA_DIR):
    st.error(
        "The 'ml-100k' folder was not found. Download ml-100k.zip from "
        "https://grouplens.org/datasets/movielens/100k/ and extract it next to app.py."
    )
    st.stop()

M = load_everything()

tab_home, tab_find, tab_rank = st.tabs(["Home", "Find Movies", "Rankings"])

# ============================ HOME ============================
with tab_home:
    st.markdown(
        '<div class="hero"><h1>Discover Your Next <span class="grad">Favourite Movie</span></h1>'
        "<p>Get personalized movie recommendations based on your preferences!</p>"
        f"{hero_art()}</div>",
        unsafe_allow_html=True,
    )

    occupations = sorted(M["users"]["occupation"].unique())
    with st.form("profile"):
        left, right = st.columns([1.25, 1], gap="large")
        with left:
            st.markdown('<div class="sec-t">Tell us about yourself</div>', unsafe_allow_html=True)
            c1, c2, c3 = st.columns([1, 1, 1.2])
            p_age = c1.number_input("Age", min_value=10, max_value=90, value=25, step=1, key="p_age")
            p_gender = c2.selectbox("Gender", ["Male", "Female"], key="p_gender")
            p_occ = c3.selectbox("Occupation", occupations, index=occupations.index("student"),
                                 key="p_occ")
            mode = segmented("A movie must match", ["Any selected genre", "All selected genres"],
                             key="p_mode")
        with right:
            st.markdown('<div class="sec-t">Your favourite genres</div>', unsafe_allow_html=True)
            st.markdown('<div class="sec-h">Pick any number. Leave empty to see everything.</div>',
                        unsafe_allow_html=True)
            p_genres = genre_picker()

        _, b1, b2, _ = st.columns([2.2, 2, 1, 2.2])
        with b1:
            st.form_submit_button("Get Recommendations", type="primary")
        with b2:
            st.form_submit_button("Reset", on_click=reset_profile)

    section("Recommended Movies", "Based on your preferences ✨")
    t1, t2, t3 = st.columns([1.3, 1.1, 1])
    p_sort = t1.selectbox("Sort by", ["Best match", "Newest first", "Oldest first"], key="p_sort")
    p_n = t2.slider("How many movies", 5, 30, 10, key="p_n")
    with t3:
        p_view = segmented("View", ["Cards", "Table"], key="p_view")

    result, n_close = recommend_for_profile(
        M, p_age, "M" if p_gender == "Male" else "F", p_occ, p_genres,
        mode == "All selected genres", p_n, p_sort,
    )

    if result.empty:
        st.markdown(
            '<div class="empty"><b>No movies match every genre you picked</b>'
            'Switch to "Any selected genre" or remove a genre, then press Get Recommendations.</div>',
            unsafe_allow_html=True,
        )
    elif p_view == "Cards":
        show_cards([
            card_html(
                r["Movie"], r["Release date"], r["Genres"],
                rating_meta(r["Release date"], r["Expected rating"]),
                rank=int(r["Match rank"]) if p_sort == "Best match" else None,
                highlight=tuple(g for g in p_genres if g in r["Genres"]),
                rating_tip=f'Expected rating {r["Expected rating"]:.2f} out of 5, from {int(r["Total ratings"])} ratings',
            )
            for _, r in result.iterrows()
        ])
    else:
        st.dataframe(
            result.drop(columns=["Match rank"]), hide_index=True,
            column_config={"Release date": st.column_config.DateColumn(format="DD MMM YYYY")},
        )

    if not result.empty:
        st.caption(
            f"Scores come from all {len(M['user_ids'])} viewers, with more weight on viewers like you "
            f"({n_close} share your occupation and are within 5 years of your age). "
            "The best matches are chosen first, then sorted the way you asked."
        )

# ============================ FIND MOVIES ============================
with tab_find:
    section("Find movies like one you love", "Based on what the same viewers rated alike")
    default = int(np.where(M["titles"] == "Toy Story (1995)")[0][0]) if "Toy Story (1995)" in M["titles"] else 0
    s1, s2 = st.columns([2, 1])
    choice = s1.selectbox("Pick a movie", range(len(M["labels"])), index=default,
                          format_func=lambda k: M["labels"][k], key="s_movie")
    n2 = s2.slider("How many movies", 5, 20, 10, key="n2")
    sim = similar_movies(M, choice, n2)
    show_cards([
        card_html(
            r["Movie"], r["Release date"], r["Genres"],
            f'<span>{html.escape(fmt_date(r["Release date"]))}</span><span class="dot"></span>'
            f'<span class="mv-bar"><div style="width:{max(r["Similarity"], 0) * 100:.0f}%"></div></span>'
            f'<b>{r["Similarity"] * 100:.0f}%</b>',
            rating_tip="Similarity to the movie you picked",
        )
        for _, r in sim.iterrows()
    ])
    st.caption(f"Only movies with at least {MIN_RATINGS} ratings are shown, to avoid unreliable matches.")

# ============================ RANKINGS ============================
with tab_rank:
    section("Movie rankings", "Every movie ranked by what viewers gave it")
    r1, r2, r3, r4 = st.columns([1.3, 1.2, 1.1, 1])
    with r1:
        rank_by = segmented("Rank by", ["Average rating", "Most rated"], key="rk_by")
    min_r = r2.slider("Minimum ratings a movie needs", 1, 300, 50, key="rk_min")
    genre_f = r3.selectbox("Genre", ["All genres"] + GENRES[1:], key="rk_genre")
    top_n = r4.slider("Chart shows top", 5, 30, 15, key="rk_top")

    rk = build_ranking(M, rank_by, min_r, genre_f)
    if rk.empty:
        st.markdown('<div class="empty"><b>No movies meet these filters</b>'
                    "Lower the minimum number of ratings or choose another genre.</div>",
                    unsafe_allow_html=True)
    else:
        best = rk.iloc[0]
        st.markdown(
            '<div class="stat-row">'
            f'<div class="stat"><b>{len(rk):,}</b><span>movies ranked</span></div>'
            f'<div class="stat"><b>{rk["Average rating"].mean():.2f} / 5</b><span>average rating of these movies</span></div>'
            f'<div class="stat"><b>{html.escape(str(best["Movie"]))}</b><span>ranked number 1</span></div>'
            "</div>",
            unsafe_allow_html=True,
        )

        rows = []
        for _, r in rk.head(top_n).iterrows():
            pos = int(r["Rank"])
            medal = f" g{pos}" if pos <= 3 else ""
            year = "" if pd.isna(r["Year"]) else f"<small>{int(r['Year'])}</small>"
            width = r["Average rating"] / 5 * 100
            rows.append(
                f'<div class="rk-row"><div class="rk-pos{medal}">{pos}</div>'
                f'<div><div class="rk-name">{html.escape(str(r["Movie"]))}{year}</div>'
                f'<div class="rk-bar"><div style="width:{width:.0f}%"></div></div></div>'
                f'<div class="rk-val"><b>{r["Average rating"]:.2f}</b>{int(r["Ratings"])} ratings</div></div>'
            )
        st.markdown('<div class="rk">' + "".join(rows) + "</div>", unsafe_allow_html=True)
        st.caption("Bars show the average rating out of 5.")

        section("Full ranking", f"All {len(rk):,} movies. Use the search icon in the table to find one.")
        st.dataframe(
            rk, hide_index=True, height=420,
            column_config={
                "Year": st.column_config.NumberColumn(format="%d"),
                "Average rating": st.column_config.ProgressColumn(
                    "Average rating", min_value=0, max_value=5, format="%.2f"),
            },
        )