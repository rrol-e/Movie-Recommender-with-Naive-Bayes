# Movie Recommender with Naive Bayes

A binary classification recommender system built with **Bernoulli Naive Bayes** on the [MovieLens 1M](https://grouplens.org/datasets/movielens/1m/) dataset.

Given a target movie (*American Beauty*, 1999), the model predicts whether a user will **like** it based on which other movies they have watched. The script runs the experiment across **four different "like" thresholds** (rating > 1, > 2, > 3, > 4) and compares their effectiveness side-by-side.

---

## How It Works

| Step | Description |
|------|-------------|
| **Data Loading** | Loads `ratings.dat` (1M ratings) and `movies.dat` (titles & genres) |
| **Matrix Construction** | Builds a 6,040 × 3,706 user-movie rating matrix |
| **Feature Engineering** | Binarises ratings: 1 = watched, 0 = not watched |
| **Labelling** | Binary label per user: liked target movie (1) or not (0) |
| **Model** | `BernoulliNB` from scikit-learn |
| **Evaluation** | Accuracy, ROC-AUC, full classification report per threshold |
| **Recommendations** | Top-10 movies most predictive of liking the target film |

---

## Dataset

This project uses the **MovieLens 1M** dataset (not included in this repo due to size).

1. Download it from: https://grouplens.org/datasets/movielens/1m/
2. Extract and place the `ml-1m/` folder in the project root so it looks like:

```
Movie Recommender with Naive Bayes/
├── ml-1m/
│   ├── movies.dat
│   ├── ratings.dat
│   └── users.dat
├── main.py
├── requirements.txt
└── README.md
```

---

## Setup

```bash
# 1. Clone the repo
git clone <your-repo-url>
cd "Movie Recommender with Naive Bayes"

# 2. Install dependencies
pip install -r requirements.txt

# 3. Add the dataset (see above)

# 4. Run
python main.py
```

---

## Sample Output

```
============================================================
DATASET OVERVIEW
============================================================
  Total ratings : 1,000,209
  Unique users  : 6,040
  Unique movies : 3,706

============================================================
TARGET MOVIE  ->  American Beauty (1999)  (id=2858)
============================================================
  Users who rated this movie : 3,428

------------------------------------------------------------
THRESHOLD = 3  (liked if rating > 3)
------------------------------------------------------------
  Positive (liked)   : 2,253  (65.7%)
  Negative (disliked): 1,175  (34.3%)

  Accuracy : 0.7257
  ROC-AUC  : 0.7804

  Top-10 movies that predict LIKING this film:
     1. Schindler's List (1993)  (P=0.812)
     2. Silence of the Lambs, The (1991)  (P=0.801)
     ...
```

---

## Threshold Comparison

| Threshold | % Liked | Notes |
|-----------|---------|-------|
| > 1 | ~99% | Trivially easy, not informative |
| > 2 | ~90% | Still heavily imbalanced |
| > 3 | ~65% | **Recommended sweet spot** |
| > 4 | ~25% | Captures only strong preferences |

---

## Project Structure

```
main.py          — Full pipeline: load → train → evaluate → recommend
requirements.txt — Python dependencies
README.md        — This file
```

---

## References

- F. Maxwell Harper and Joseph A. Konstan. 2015. *The MovieLens Datasets: History and Context.* ACM Transactions on Interactive Intelligent Systems (TiiS) 5, 4, Article 19.
