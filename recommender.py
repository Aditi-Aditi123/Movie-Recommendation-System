"""
Movie Recommender System - MovieLens 100K
Technique : Item-based Collaborative Filtering (cosine similarity)
Libraries : pandas, numpy, matplotlib, seaborn, scikit-learn

Run:  python recommender.py
The script downloads the dataset automatically if the 'ml-100k' folder is missing.
Plots are saved in the 'outputs' folder.
"""

import os
import zipfile
import urllib.request

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # save plots to files instead of opening windows
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

# ----------------------------------------------------------------------------
# Settings (change these if you want)
# ----------------------------------------------------------------------------
DATA_DIR = "ml-100k"
OUT_DIR = "outputs"
URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
K_NEIGHBOURS = 20          # similar items used to predict a rating
TOP_N = 10                 # list size used for Precision@K, Recall@K, NDCG@K
DISPLAY_N = 5              # recommendations shown per user in the demo
RELEVANT_THRESHOLD = 4     # a rating >= 4 counts as "liked"
RANDOM_STATE = 42
SAMPLE_USERS = [1, 50, 100, 200, 300]

os.makedirs(OUT_DIR, exist_ok=True)
sns.set_style("whitegrid")


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ----------------------------------------------------------------------------
# Q1. DATASET SELECTION
# ----------------------------------------------------------------------------
section("Q1. DATASET SELECTION")
print("Name   : MovieLens 100K")
print("Source : GroupLens Research, University of Minnesota")
print("Link   : https://grouplens.org/datasets/movielens/100k/")


def download_dataset():
    if os.path.isdir(DATA_DIR):
        print(f"Dataset folder '{DATA_DIR}' found.")
        return
    print("Dataset not found. Downloading (about 5 MB)...")
    try:
        urllib.request.urlretrieve(URL, "ml-100k.zip")
        with zipfile.ZipFile("ml-100k.zip") as z:
            z.extractall(".")
        print("Download complete.")
    except Exception as e:
        raise SystemExit(
            f"Could not download the dataset ({e}).\n"
            "Download ml-100k.zip manually from "
            "https://grouplens.org/datasets/movielens/100k/ and extract it "
            "next to this script so that the 'ml-100k' folder exists."
        )


download_dataset()

# ----------------------------------------------------------------------------
# Q2. PROBLEM STATEMENT
# ----------------------------------------------------------------------------
section("Q2. PROBLEM STATEMENT")
print("Goal: recommend movies a user is likely to enjoy, based on the ratings")
print("given by many users, to reduce information overload.")
print("Objectives: (1) predict ratings, (2) generate top-N recommendations,")
print("            (3) evaluate the model with RMSE, MAE, Precision, Recall, F1, NDCG.")

# ----------------------------------------------------------------------------
# Q3. DATASET DESCRIPTION
# ----------------------------------------------------------------------------
section("Q3. DATASET DESCRIPTION")
genre_cols = [
    "unknown", "Action", "Adventure", "Animation", "Children", "Comedy",
    "Crime", "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror",
    "Musical", "Mystery", "Romance", "Sci-Fi", "Thriller", "War", "Western",
]

ratings = pd.read_csv(
    f"{DATA_DIR}/u.data", sep="\t",
    names=["user_id", "item_id", "rating", "timestamp"],
)
users = pd.read_csv(
    f"{DATA_DIR}/u.user", sep="|",
    names=["user_id", "age", "gender", "occupation", "zip_code"],
)
items = pd.read_csv(
    f"{DATA_DIR}/u.item", sep="|", encoding="latin-1",
    names=["item_id", "title", "release_date", "video_release_date", "imdb_url"]
    + genre_cols,
)

n_users = ratings["user_id"].nunique()
n_items = items["item_id"].nunique()
n_ratings = len(ratings)
sparsity = 1 - n_ratings / (n_users * n_items)

print(f"u.data (ratings): {ratings.shape[0]} rows, columns = {list(ratings.columns)}")
print(f"u.user (users)  : {users.shape[0]} rows, columns = {list(users.columns)}")
print(f"u.item (movies) : {items.shape[0]} rows, {items.shape[1]} columns "
      f"(id, title, release date, URL, 19 genre flags)")
print(f"\nTotal ratings : {n_ratings}")
print(f"Total users   : {n_users}")
print(f"Total items   : {n_items}")
print(f"Rating scale  : {ratings['rating'].min()} to {ratings['rating'].max()}")
print(f"Sparsity      : {sparsity:.2%} of the user-item matrix is empty")
print("\nFirst 5 ratings:")
print(ratings.head().to_string(index=False))

# ----------------------------------------------------------------------------
# Q4. DATA PREPROCESSING
# ----------------------------------------------------------------------------
section("Q4. DATA PREPROCESSING")
print("Missing values in ratings:\n", ratings.isnull().sum().to_string())
print("\nMissing values in users:\n", users.isnull().sum().to_string())
missing_items = items.isnull().sum()
print("\nMissing values in movies (only columns with missing data):\n",
      missing_items[missing_items > 0].to_string())

dup_rows = ratings.duplicated().sum()
dup_pairs = ratings.duplicated(subset=["user_id", "item_id"]).sum()
print(f"\nFully duplicated rating rows        : {dup_rows}")
print(f"Duplicate (user, movie) rating pairs: {dup_pairs}")

# Cleaning steps
ratings = ratings.drop_duplicates(subset=["user_id", "item_id"])
items = items.drop(columns=["video_release_date", "imdb_url"])  # empty / not needed
items["release_date"] = items["release_date"].fillna("Unknown")
ratings["date"] = pd.to_datetime(ratings["timestamp"], unit="s")

# Merge all three tables for EDA
data = ratings.merge(items[["item_id", "title"]], on="item_id").merge(users, on="user_id")

print("\nCleaning done:")
print(" - removed duplicate (user, movie) pairs")
print(" - dropped 'video_release_date' (all empty) and 'imdb_url' (not needed)")
print(" - filled missing release_date with 'Unknown'")
print(" - converted Unix timestamp to a proper date")
print(" - merged ratings + movies + users into one table")
print(f"Final merged shape: {data.shape}")

# ----------------------------------------------------------------------------
# Q5. EXPLORATORY DATA ANALYSIS
# ----------------------------------------------------------------------------
section("Q5. EXPLORATORY DATA ANALYSIS")

# Graph 1: rating distribution
plt.figure(figsize=(6, 4))
sns.countplot(x="rating", data=ratings, color="steelblue")
plt.title("Distribution of Ratings")
plt.xlabel("Rating")
plt.ylabel("Number of ratings")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/1_rating_distribution.png", dpi=150)
plt.close()

# Graph 2: ratings per user
ratings_per_user = ratings.groupby("user_id").size()
plt.figure(figsize=(6, 4))
sns.histplot(ratings_per_user, bins=40, color="darkorange")
plt.title("Number of Ratings per User")
plt.xlabel("Ratings given by a user")
plt.ylabel("Number of users")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/2_ratings_per_user.png", dpi=150)
plt.close()

# Graph 3: top 10 most rated movies
top_movies = data["title"].value_counts().head(10)
plt.figure(figsize=(8, 4.5))
plt.barh(top_movies.index[::-1], top_movies.values[::-1], color="seagreen")
plt.title("Top 10 Most Rated Movies")
plt.xlabel("Number of ratings")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/3_top10_most_rated.png", dpi=150)
plt.close()

# Graph 4: movies per genre
genre_counts = items[genre_cols].sum().sort_values()
plt.figure(figsize=(7, 5))
plt.barh(genre_counts.index, genre_counts.values, color="mediumpurple")
plt.title("Number of Movies per Genre")
plt.xlabel("Number of movies")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/4_movies_per_genre.png", dpi=150)
plt.close()

print(f"4 graphs saved in the '{OUT_DIR}' folder.\n")
print("Observations:")
print(f" - Average rating is {ratings['rating'].mean():.2f}; the most common rating is "
      f"{ratings['rating'].mode()[0]}. Users tend to rate movies positively.")
print(f" - Each user rated {ratings_per_user.min()} to {ratings_per_user.max()} movies "
      f"(median {ratings_per_user.median():.0f}). Most users rate few movies, a few rate many.")
print(f" - Most rated movie: {top_movies.index[0]} ({top_movies.iloc[0]} ratings).")
print(f" - Most common genre: {genre_counts.index[-1]} ({int(genre_counts.iloc[-1])} movies).")
print(f" - The matrix is {sparsity:.1%} empty, so most user-movie pairs are unrated (sparsity).")

# ----------------------------------------------------------------------------
# Q6. RECOMMENDATION TECHNIQUE
# ----------------------------------------------------------------------------
section("Q6. RECOMMENDATION TECHNIQUE")
print("Technique: Item-based Collaborative Filtering with cosine similarity.")
print("Working  : 1) build a user x movie rating matrix")
print("           2) compute cosine similarity between movies (columns)")
print("           3) predict a user's rating for a movie from the ratings the user")
print("              gave to the most similar movies")
print("           4) recommend the unseen movies with the highest scores")
print("Why      : the dataset has explicit ratings, the method is easy to explain,")
print("           needs no movie content data, and works well for this dataset size.")

# ----------------------------------------------------------------------------
# Q7. MODEL IMPLEMENTATION
# ----------------------------------------------------------------------------
section("Q7. MODEL IMPLEMENTATION")
print("Libraries: pandas, numpy, matplotlib, seaborn, scikit-learn | Tool: VS Code, Python 3")

# Map ids to matrix positions
user_ids = np.sort(ratings["user_id"].unique())
item_ids = np.sort(items["item_id"].unique())
user_to_idx = {u: k for k, u in enumerate(user_ids)}
item_to_idx = {i: k for k, i in enumerate(item_ids)}
ratings["u"] = ratings["user_id"].map(user_to_idx)
ratings["i"] = ratings["item_id"].map(item_to_idx)

# Train / test split (80% / 20%)
train, test = train_test_split(ratings, test_size=0.2, random_state=RANDOM_STATE)
print(f"Train ratings: {len(train)} | Test ratings: {len(test)}")

# User x item matrix from the training data (0 = not rated)
train_matrix = np.zeros((len(user_ids), len(item_ids)))
train_matrix[train["u"].values, train["i"].values] = train["rating"].values

# Item-item cosine similarity
item_sim = cosine_similarity(train_matrix.T)
np.fill_diagonal(item_sim, 0)
print(f"Item similarity matrix shape: {item_sim.shape}")

# Helper statistics for fallback predictions
global_mean = train["rating"].mean()
counts = (train_matrix > 0).sum(axis=0)
item_mean = np.where(counts > 0, train_matrix.sum(axis=0) / np.maximum(counts, 1), global_mean)


def predict_rating(u, i, k=K_NEIGHBOURS):
    """Predict the rating of user u for item i using the k most similar rated items."""
    user_row = train_matrix[u]
    rated = np.where(user_row > 0)[0]
    if len(rated) == 0:
        return item_mean[i]
    sims = item_sim[i, rated]
    if len(rated) > k:
        top = np.argpartition(sims, -k)[-k:]
        sims, rated = sims[top], rated[top]
    denom = np.abs(sims).sum()
    if denom == 0:
        return item_mean[i]
    return float(np.clip(np.dot(sims, user_row[rated]) / denom, 1, 5))


def recommend(u, n=TOP_N):
    """Return the indices and scores of the top-n unseen items for user u."""
    scores = item_sim @ train_matrix[u]
    scores[train_matrix[u] > 0] = -np.inf  # do not recommend already-rated movies
    top = np.argsort(scores)[::-1][:n]
    return top, scores[top]


print("Model ready: predict_rating() and recommend() defined.")

# ----------------------------------------------------------------------------
# Q8. RECOMMENDATION GENERATION
# ----------------------------------------------------------------------------
section("Q8. RECOMMENDATION GENERATION")
title_of = dict(zip(items["item_id"], items["title"]))
rec_rows = []

for uid in SAMPLE_USERS:
    if uid not in user_to_idx:
        continue
    u = user_to_idx[uid]
    liked = train[(train["u"] == u)].sort_values("rating", ascending=False).head(3)
    print(f"\nUser {uid} - movies this user rated highly:")
    for _, r in liked.iterrows():
        print(f"   {int(r['rating'])} stars  {title_of[item_ids[int(r['i'])]]}")

    top_idx, _ = recommend(u, DISPLAY_N)
    print(f"Top {DISPLAY_N} recommendations for user {uid}:")
    for rank, i in enumerate(top_idx, start=1):
        est = predict_rating(u, i)
        title = title_of[item_ids[i]]
        print(f"   {rank}. {title}  (estimated rating: {est:.2f})")
        rec_rows.append({"user_id": uid, "rank": rank, "movie": title,
                         "estimated_rating": round(est, 2)})

pd.DataFrame(rec_rows).to_csv(f"{OUT_DIR}/sample_recommendations.csv", index=False)
print(f"\nRecommendations saved to {OUT_DIR}/sample_recommendations.csv")

# ----------------------------------------------------------------------------
# Q9. MODEL EVALUATION
# ----------------------------------------------------------------------------
section("Q9. MODEL EVALUATION")

# --- Rating prediction: RMSE and MAE ---
y_true = test["rating"].values
y_pred = np.array([predict_rating(u, i) for u, i in zip(test["u"], test["i"])])
rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
mae = mean_absolute_error(y_true, y_pred)

y_base = item_mean[test["i"].values]  # simple baseline: average rating of the movie
rmse_base = np.sqrt(np.mean((y_true - y_base) ** 2))
mae_base = mean_absolute_error(y_true, y_base)

print("Rating prediction (lower is better):")
print(f"  Item-based CF   : RMSE = {rmse:.4f}, MAE = {mae:.4f}")
print(f"  Baseline (movie average): RMSE = {rmse_base:.4f}, MAE = {mae_base:.4f}")

# --- Ranking quality: Precision@K, Recall@K, F1@K, NDCG@K ---
relevant_test = test[test["rating"] >= RELEVANT_THRESHOLD].groupby("u")["i"].apply(set)
all_scores = train_matrix @ item_sim
all_scores[train_matrix > 0] = -np.inf

precisions, recalls, ndcgs = [], [], []
for u, relevant in relevant_test.items():
    top = np.argsort(all_scores[u])[::-1][:TOP_N]
    hits = np.array([1 if i in relevant else 0 for i in top])
    precisions.append(hits.sum() / TOP_N)
    recalls.append(hits.sum() / len(relevant))
    dcg = np.sum(hits / np.log2(np.arange(2, TOP_N + 2)))
    idcg = np.sum(1 / np.log2(np.arange(2, min(len(relevant), TOP_N) + 2)))
    ndcgs.append(dcg / idcg)

precision = np.mean(precisions)
recall = np.mean(recalls)
f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

print(f"\nTop-{TOP_N} ranking (higher is better, 'liked' = rating >= {RELEVANT_THRESHOLD}, "
      f"{len(relevant_test)} users evaluated):")
print(f"  Precision@{TOP_N} = {precision:.4f}")
print(f"  Recall@{TOP_N}    = {recall:.4f}")
print(f"  F1-score@{TOP_N}  = {f1:.4f}")
print(f"  NDCG@{TOP_N}      = {np.mean(ndcgs):.4f}")

print("\nExplanation:")
print(f" - RMSE {rmse:.2f} and MAE {mae:.2f} mean predictions are off by about "
      f"{mae:.2f} stars on a 1-5 scale.")
print(f" - Precision@{TOP_N} {precision:.2f}: on average {precision * TOP_N:.1f} of the "
      f"{TOP_N} recommended movies were ones the user later rated {RELEVANT_THRESHOLD}+.")
print(f" - Recall is low because users have many liked movies but we only show {TOP_N}.")
print(" - Scores are modest because the matrix is very sparse; this is normal for")
print("   a simple collaborative filtering model.")

# ----------------------------------------------------------------------------
# Q10. CONCLUSION AND FUTURE SCOPE
# ----------------------------------------------------------------------------
section("Q10. CONCLUSION AND FUTURE SCOPE")
print("Conclusion:")
print(" - Item-based collaborative filtering built on MovieLens 100K gives useful")
print("   movie recommendations without any content information.")
print("Limitations:")
print(" - Cold start: new users or new movies have no ratings.")
print(" - Sparsity: most of the rating matrix is empty.")
print(" - Popularity bias and no use of genres, age, or time.")
print("Future scope:")
print(" - Hybrid model (collaborative + content-based with genres).")
print(" - Matrix factorization (SVD) or deep learning models.")
print(" - Use the larger MovieLens 1M / 25M datasets and a web interface.")