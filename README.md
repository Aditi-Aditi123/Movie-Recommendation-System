# Movie Rec Sys: Movie Recommender System

A movie recommender built on the real **MovieLens 100K** dataset. It has two parts:

1. **`recommender.py`**: a report-style script (Q1 to Q10) that builds and evaluates an item-based collaborative filtering model.
2. **`app.py`**: a website (Streamlit) where a user enters their age, gender, occupation and favourite genres and gets movie recommendations. It also has a similar-movies finder and a movie rankings page.

---

## Features of the website

| Page | What it does |
|---|---|
| **Home** | The user enters age, gender, occupation and any number of favourite genres, then presses *Get Recommendations*. Results can be sorted by best match, newest first or oldest first, shown as cards or a table. |
| **Find Movies** | Pick a movie and see the movies most similar to it (item-based collaborative filtering). |
| **Rankings** | Ranks every movie by average rating or by number of ratings. Has a minimum-ratings filter, a genre filter, a top-N chart and a full searchable ranking table. |

---

## Project structure

```
movie_rms/
  app.py              # Streamlit website
  recommender.py      # Report script: preprocessing, EDA, model, evaluation (Q1 to Q10)
  requirements.txt    # Python libraries
  README.md           # This file
  .streamlit/
    config.toml       # Dark theme colours for the website
  ml-100k/            # MovieLens 100K dataset (u.data, u.item, u.user, ...)
  outputs/            # Graphs and CSV created by recommender.py
```

---

## How to run

1. Install Python 3.9 or newer.
2. Install the libraries:
   ```
   pip install -r requirements.txt
   ```
3. Get the dataset. Download `ml-100k.zip` from https://grouplens.org/datasets/movielens/100k/ and extract it so that `ml-100k/u.data` exists next to the scripts. (`recommender.py` tries to download it automatically, but this can fail on some Windows setups because of SSL certificates.)
4. Run the report script:
   ```
   python recommender.py
   ```
5. Start the website:
   ```
   streamlit run app.py
   ```
   It opens at http://localhost:8501.

---

## Dataset

- **Name:** MovieLens 100K
- **Source:** GroupLens Research, University of Minnesota
- **Link:** https://grouplens.org/datasets/movielens/100k/
- **Size:** 100,000 ratings, 943 users, 1,682 movies, rating scale 1 to 5
- **Files used:**
  - `u.data`: user_id, item_id, rating, timestamp
  - `u.user`: user_id, age, gender, occupation, zip_code
  - `u.item`: movie id, title, release date, URL and 19 genre flags
- **Sparsity:** about 93.7% of the user-movie matrix is empty.

---

## Technical details

### Language and libraries

| Tool | Used for |
|---|---|
| **Python 3** | Main language |
| **pandas** | Loading, cleaning and merging the data, building tables |
| **NumPy** | Matrix operations, weighted averages, sorting |
| **scikit-learn** | Cosine similarity, train/test split, MAE |
| **matplotlib** and **seaborn** | Exploratory data analysis graphs (saved as PNG files) |
| **Streamlit** | The website (widgets, tabs, forms, tables, caching) |
| **HTML and CSS** (inside Streamlit) | Custom dark theme, top navigation bar, movie cards, ranking chart, inline SVG hero artwork |
| **Google Fonts (Poppins)** | Website font (falls back to a system font when offline) |
| **VS Code** | Development environment |

### Data preprocessing

- Checked for missing values and duplicates (none in the ratings).
- Dropped `video_release_date` (completely empty) and `imdb_url` (not needed).
- Filled the one missing release date with "Unknown".
- Converted the Unix timestamp to a date.
- Merged ratings, movies and users into one table.
- Cleaned titles for display, for example "Shawshank Redemption, The (1994)" becomes "The Shawshank Redemption".

### Model 1: item-based collaborative filtering (`recommender.py` and the Find Movies page)

1. Build a user x movie rating matrix.
2. Compute **cosine similarity** between movies (columns).
3. **Rating prediction:** the predicted rating of a movie for a user is the similarity-weighted average of the user's ratings on the 20 most similar movies they rated.
4. **Top-N recommendation:** movies the user has not rated are scored by their summed similarity to the movies the user rated, and the highest scores are recommended.
5. The Find Movies page uses the same similarity matrix and only shows movies with at least 20 ratings, to avoid unreliable matches.

### Model 2: profile-based recommendation for new users (Home page)

This handles the **cold-start** problem: a new user has no rating history, only a profile.

1. Every existing user gets a **similarity weight** to the new user. Same occupation and same gender increase the weight, and the weight shrinks as the age gap grows (exponential decay).
2. Each movie gets a **weighted average rating** from all users, using those weights.
3. The score is **shrunk towards the overall average** for movies with little weight (a Bayesian-style average), so a movie with one lucky rating cannot rank first.
4. Movies are **filtered by the chosen genres** ("any selected genre" or "all selected genres").
5. The top movies are picked by score, then optionally sorted by release date.

This is demographic filtering combined with genre-based content filtering. It is a different technique from Model 1.

### Rankings page

- Ranks movies by **average rating** (ties broken by number of ratings) or by **number of ratings**.
- A **minimum-ratings filter** (default 50) keeps movies with only a few ratings from topping the list.
- Can be filtered by genre. Shows a top-N bar chart and a full table with search.

### Evaluation (`recommender.py`)

- **Split:** 80% train and 20% test (random, fixed seed 42).
- **Rating prediction:** RMSE and MAE, compared with a baseline that predicts each movie's average rating.
- **Ranking quality:** Precision@10, Recall@10, F1-score@10 and NDCG@10. A movie counts as relevant when the user rated it 4 or higher in the test set.
- The evaluation covers Model 1 only. The profile-based recommender on the Home page is not part of this evaluation.

### Software design notes

- `@st.cache_resource` loads the data and builds the similarity matrix once, so the website stays fast after the first load.
- `st.form` groups the profile inputs, so recommendations update only when *Get Recommendations* is pressed.
- The top navigation bar is Streamlit tabs styled with CSS, with the brand name added through a CSS pseudo-element.
- The dataset has no poster images, so each movie card uses a coloured poster-style tile based on its genres, with the release year.

---

## Limitations

- **Cold start:** Model 1 cannot recommend for brand-new users or brand-new movies. Model 2 reduces this for new users but only uses coarse profile information.
- **Sparsity:** most of the rating matrix is empty, which limits accuracy.
- **Popularity bias:** well-rated popular movies tend to rank high.
- **Old data:** MovieLens 100K was collected in 1997 and 1998, so it has no recent movies.
- **Rating scale:** ratings are 1 to 5, so the website shows "out of 5".

## Future scope

- Hybrid model that combines collaborative filtering with content features such as genres.
- Matrix factorization (SVD) or neural recommenders.
- Larger datasets (MovieLens 1M or 25M) and real movie posters through a movie API.
- User accounts so new users can save ratings and improve their own recommendations.

---

## Credits

- Dataset: F. Maxwell Harper and Joseph A. Konstan. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems, 2015. Provided by GroupLens Research.
