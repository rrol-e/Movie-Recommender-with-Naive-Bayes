import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score

# ---------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------
ratings_path = "ml-1m/ratings.dat"
movies_path  = "ml-1m/movies.dat"

df = pd.read_csv(
    ratings_path,
    sep="::",
    header=None,
    names=["user_id", "movie_id", "rating", "timestamp"],
    engine="python",
)

movies_df = pd.read_csv(
    movies_path,
    sep="::",
    header=None,
    names=["movie_id", "title", "genres"],
    engine="python",
    encoding="latin-1",
)
movie_titles = dict(zip(movies_df["movie_id"], movies_df["title"]))

n_users  = df["user_id"].nunique()
n_movies = df["movie_id"].nunique()

print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)
print(f"  Total ratings : {len(df):,}")
print(f"  Unique users  : {n_users:,}")
print(f"  Unique movies : {n_movies:,}")
print(f"  Rating range  : {df['rating'].min()} - {df['rating'].max()}")
print()

# ---------------------------------------------
# 2. BUILD USER x MOVIE RATING MATRIX
# ---------------------------------------------
def build_rating_matrix(df, n_users, n_movies):
    """Returns (matrix, movie_id -> column_index mapping)."""
    data = np.zeros((n_users, n_movies), dtype=np.int8)
    movie_id_mapping = {}
    for user_id, movie_id, rating in zip(df["user_id"], df["movie_id"], df["rating"]):
        if movie_id not in movie_id_mapping:
            movie_id_mapping[movie_id] = len(movie_id_mapping)
        data[user_id - 1, movie_id_mapping[movie_id]] = rating
    return data, movie_id_mapping

print("Building user-movie rating matrix ... ", end="", flush=True)
data, movie_id_mapping = build_rating_matrix(df, n_users, n_movies)
print("done.")
print(f"  Matrix shape  : {data.shape}\n")

# ---------------------------------------------
# 3. TARGET MOVIE
# ---------------------------------------------
TARGET_MOVIE_ID = 2858   # American Beauty (1999) -- most-rated film in dataset
target_title    = movie_titles.get(TARGET_MOVIE_ID, f"Movie {TARGET_MOVIE_ID}")

if TARGET_MOVIE_ID not in movie_id_mapping:
    raise KeyError(f"Movie id {TARGET_MOVIE_ID} not found in mapping.")

target_col = movie_id_mapping[TARGET_MOVIE_ID]

# Features: all movies except the target
X_raw = np.delete(data, target_col, axis=1)
Y_raw = data[:, target_col]

# Keep only users who actually rated the target movie
mask = Y_raw > 0
X    = X_raw[mask]
Y    = Y_raw[mask]

# Corresponding movie ids for the feature columns (for recommendation display)
feature_movie_ids = [mid for mid, idx in sorted(movie_id_mapping.items(), key=lambda x: x[1])
                     if idx != target_col]

print("=" * 60)
print(f"TARGET MOVIE  ->  {target_title}  (id={TARGET_MOVIE_ID})")
print("=" * 60)
print(f"  Users who rated this movie : {len(Y):,}")
print()

# ---------------------------------------------
# 4. EXPERIMENT: MULTIPLE "LIKE" THRESHOLDS
# ---------------------------------------------
# Ratings are 1-5.  "Liked" means rating > threshold.
# We try threshold in {1, 2, 3, 4} to show how the boundary affects
# class balance, model accuracy, and recommendation quality.

thresholds = [1, 2, 3, 4]
results = []   # collect summary rows for the comparison table

for threshold in thresholds:
    print("-" * 60)
    print(f"THRESHOLD = {threshold}  (liked if rating > {threshold})")
    print("-" * 60)

    # Binary labels
    Y_bin = (Y > threshold).astype(np.int8)

    n_pos = int(Y_bin.sum())
    n_neg = len(Y_bin) - n_pos
    print(f"  Positive (liked)   : {n_pos:,}  ({100*n_pos/len(Y_bin):.1f}%)")
    print(f"  Negative (disliked): {n_neg:,}  ({100*n_neg/len(Y_bin):.1f}%)")

    # Train / test split
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y_bin, test_size=0.2, random_state=42
    )

    # Binarise features: 1 = user gave any rating (watched), 0 = not watched
    X_train_bin = (X_train > 0).astype(np.int8)
    X_test_bin  = (X_test  > 0).astype(np.int8)

    # -- Train Bernoulli Naive Bayes --
    model = BernoulliNB()
    model.fit(X_train_bin, Y_train)

    # -- Evaluate --
    Y_pred      = model.predict(X_test_bin)
    Y_pred_prob = model.predict_proba(X_test_bin)[:, 1]

    acc = accuracy_score(Y_test, Y_pred)
    try:
        auc = roc_auc_score(Y_test, Y_pred_prob)
    except ValueError:
        auc = float("nan")   # only one class present

    print(f"\n  Accuracy : {acc:.4f}")
    print(f"  ROC-AUC  : {auc:.4f}")
    print()
    print("  Classification Report:")
    print(classification_report(Y_test, Y_pred,
                                target_names=["Disliked", "Liked"],
                                zero_division=0))

    # -- Top-10 recommended movies --
    # For class 1 ("Liked"), the log-probability of each feature being 1
    # tells us how strongly watching another movie co-occurs with liking the target.
    log_probs_liked = model.feature_log_prob_[1]          # shape: (n_features,)
    top10_indices   = np.argsort(log_probs_liked)[-10:][::-1]

    print("  Top-10 movies that predict LIKING this film:")
    for rank, idx in enumerate(top10_indices, 1):
        mid   = feature_movie_ids[idx]
        title = movie_titles.get(mid, f"Movie {mid}")
        prob  = np.exp(log_probs_liked[idx])
        print(f"    {rank:2d}. {title}  (P={prob:.3f})")
    print()

    results.append({
        "Threshold": f"> {threshold}",
        "% Liked":  f"{100*n_pos/len(Y_bin):.1f}%",
        "Accuracy": f"{acc:.4f}",
        "ROC-AUC":  f"{auc:.4f}",
    })

# ---------------------------------------------
# 5. COMPARISON SUMMARY TABLE
# ---------------------------------------------
print("=" * 60)
print("SUMMARY - THRESHOLD COMPARISON")
print("=" * 60)
summary_df = pd.DataFrame(results)
print(summary_df.to_string(index=False))
print()
print("Interpretation:")
print("  * A lower threshold (e.g. >1) yields many 'liked' labels,")
print("    making the task easy but less informative.")
print("  * A higher threshold (e.g. >4) captures only strong preferences,")
print("    but with fewer positives the model may struggle to learn.")
print("  * Threshold >3 is a common balanced choice (positive = 4 or 5 stars).")
