# Movie Budgets & ROI by Genre

A Streamlit app for exploring which kinds of movies pay off, which are risky, and how a studio could split a year's production budget, using 1,547 films released 2010-2018 (budgets, box office, and extra details from TMDB).

## Run it locally

```
pip install -r requirements.txt
streamlit run app.py
```

The data files are committed, so there is no setup step beyond installing the dependencies (streamlit, plotly, pandas, numpy, scikit-learn). If Windows blocks the `streamlit` command, use `python -m streamlit run app.py` instead. The TMDB API key (`.env`) is only needed to re-run `tmdb_enrich.py` or `tmdb_recent.py`.

## What's in the app

| Tab | What it does |
| --- | --- |
| Outcome predictor | Describe a film idea (budget, genres, release month, rating, runtime, sequel, source) and see its chance of a bust, middle result or breakout, plus its typical and expected ROI. |
| Budget planner | Enter an annual budget and a risk level (Conservative, Balanced or Aggressive). Recommends a mix of film types and simulates the year 4,000 times using real films of each type. |
| Budgets | Budget distribution by genre, summary stats, and average budget with standard deviation. |
| Risk & reward | Mean ROI vs. volatility by genre, the biggest blockbuster and worst bust in each genre, and how ROI relates to budget, grosses, popularity and votes. |
| Breakouts & timing | A low-budget breakout finder, the best release months, and whether mixing genres pays off. |

The sidebar filters (release years, exclude films with no box office) apply to the analysis tabs. The Outcome predictor and Budget planner always use every 2010-2018 film.

## Repo layout

| File | What it does |
| --- | --- |
| `app.py` | The app. All five tabs. |
| `apputil.py` | Data loading, charts, the Outcome predictor model, and the Budget planner logic. No Streamlit calls, so it can be tested on its own. |
| `random_forest.py` | Random forest for bust, breakout and average performance, with its own tests (`python random_forest.py`). |
| `tmdb_enrich.py` | Adds runtime, rating, franchise, cast, crew and keyword data from TMDB to `movie_roi.csv`. |
| `tmdb_recent.py` | Pulls 2022-2024 films from TMDB as a second test set. |
| `movie_roi.csv` | The base dataset: 1,602 films (1946-2019); the app uses the 1,547 released 2010-2018. |
| `data/movie_roi_tmdb.csv` | The same films with the TMDB columns added. |
| `data/recent_films_tmdb.csv` | 534 films from 2022-2024, used only as a test set. |
| `black_background_image.jpg` | The app's background image. |

See [Data description](#data-description) for what each file and column holds.

## How the Outcome predictor works

- **Outcomes:** Bust is a gross under 2.5x the budget (ROI below 1.5), the point where a film stops losing money once marketing and the theaters' cut are counted (see [Break-even](#break-even)). Breakout is ROI of 5 or more (it grossed 6x its budget or more). Middle is everything in between.
- **Inputs, all known before release:** budget, genres, release month, US rating, runtime, sequel or franchise, and source material (book, comic, true story, video game, remake).
- **Model:** the average of a logistic regression and a random forest, trained on the 1,450 films that have a usable ROI.
- **ROI numbers:** Typical ROI is what a middle-of-the-road film like this earns. Expected ROI is the average return, each outcome's chance times that outcome's average ROI, with hits capped at +3,000% so one mega-hit can't distort it. Typical ROI is the steadier number, because a few blockbusters swing the average.
- **Testing:** for each year from 2014 to 2018, the model trained only on earlier films and predicted that year. It ranked busts better than a budget-and-genre-only model (AUC 0.73 vs 0.69) and gave better probabilities than a flat guess (log loss 0.863 vs 0.971). Typical ROI missed by 3.21 on average, compared with 3.34 for always guessing the median.
- **Limits:** these are rough odds, not predictions. The model doesn't use cast, director or marketing spend, and it only covers 2010-2018.

## Data description

### Sources

- `movie_roi.csv`: our cleaned version of `final_dataset.csv` from [ntdoris/movie-revenue-analysis](https://github.com/ntdoris/movie-revenue-analysis). That file joins box office financials from The Numbers ([Numbers API](https://github.com/api-evangelist/numbers-api): budget and domestic, foreign and worldwide gross) with TMDB details (genres, popularity, ratings, language) on a year + title key. After cleaning it has 1,602 films released 1946-2019 and 38 columns (see below).
- `data/movie_roi_tmdb.csv`: the same films with extra details from [The Movie Database (TMDB)](https://www.themoviedb.org/) (runtime, US rating, franchise, cast and crew, keywords, source material), added by `tmdb_enrich.py`. Each film was matched to TMDB by title and year: 1,488 exact matches, 54 likely matches, 3 fixed by hand and 2 with no match.
- `data/recent_films_tmdb.csv`: 534 films from 2022-2024 (the top-grossing films TMDB lists for each year that have a reported budget and revenue), pulled by `tmdb_recent.py`. Used only to check whether the 2010s patterns still hold, never to train.

### How `movie_roi.csv` was cleaned

The raw `final_dataset.csv` had 1,759 films and 39 columns. We checked it for missing values, duplicates, impossible ranges and formula errors, then:

| Problem | Films | What we did |
| --- | --- | --- |
| Leftover pandas index column (`Unnamed: 0`) | all | Dropped |
| Exact duplicate rows | 147 | Dropped |
| Same film matched to two TMDB records (e.g. *Alice in Wonderland* 2010 matched the real film and an unrelated 1-vote entry) | 10 | Kept the match with more votes |
| No TMDB genre match | 8 | Labeled "Unknown" instead of leaving it blank |
| Worldwide gross of $0 (never tracked at the box office, often streaming-only films like *Bright* and *Bird Box*) | 98 | Kept, but flagged with `no_reported_box_office = True` and set ROI, profit and profit margin to missing, so they don't count as total losses (ROI -1) |
| `genre_list` repeated the genre columns | all | Dropped |
| `release_date` stored as text | all | Converted to a date |

Result: 1,602 films and 38 columns. Profit, `pct_foreign`, and year/month vs. release date were checked against each other on every row and all matched.

### What the app uses

The app keeps the **1,547 films released 2010-2018 with a budget above $0**. Those years were chosen because each has a solid sample (124-206 films a year); earlier and later years have only a handful of films. 97 of these films have no reported box office, so the Outcome predictor and Budget planner use the remaining **1,450 films** with a usable ROI. The sidebar lets the analysis tabs include or exclude those 97 films.

| | 2010-2018 films |
| --- | --- |
| Production budget | $20K to $410.6M, median $20M |
| Worldwide gross | median $46.8M |
| ROI (profit / budget) | median 1.24, mean 2.97 (a few huge hits pull the mean up) |
| Lost money (ROI below 0) | 26% of films |
| Didn't reach break-even (gross under 2.5x budget) | 55% of films |
| Breakout (ROI 5 or more, gross 6x budget) | 15% of films |
| Most common genres | Drama 728, Comedy 514, Thriller 445, Action 411 (a film can have several) |
| Least common genres | Music 41, Documentary 25, Western 21 |
| US rating | R 648, PG-13 560, PG 202, G 15, NR 44, NC-17 2, missing 76 |
| Sequels / franchise films | 197 |
| Original language English | 97% |

### Key columns

| Column | Meaning |
| --- | --- |
| `movie`, `year`, `month`, `release_date` | Title and release date |
| `production_budget` | Reported cost to make the film, in US dollars (not adjusted for inflation, and not including marketing) |
| `domestic_gross`, `foreign_gross`, `worldwide_gross` | Box office in US dollars; worldwide = domestic + foreign |
| `profit`, `roi` | Worldwide gross minus budget, and that profit divided by budget. ROI 1.0 means the film doubled its budget |
| `profit_margin`, `pct_foreign` | Profit as a share of gross, and the share of gross earned outside the US |
| `popularity`, `vote_average`, `vote_count` | TMDB audience popularity and ratings |
| `original_language`, `genres` | Language code and a comma-separated genre list |
| `Action` ... `Western` | One 0/1 column per genre (19 genres, including TV Movie, which the app drops because it has only 3 films) |
| `no_reported_box_office` | True when the film has a budget but no box office figure |
| `runtime`, `us_certification` | Length in minutes and US rating (G, PG, PG-13, R, NR, NC-17) |
| `franchise`, `franchise_earlier_films`, `is_sequel` | TMDB collection name, how many films in it came out earlier, and whether this film is a sequel |
| `director`, `top_cast`, `production_companies`, `origin_country`, `keywords` | Crew, cast and companies (separated by `\|`) |
| `based_on_book`, `based_on_true_story`, `based_on_comic`, `based_on_video_game`, `is_remake` | Source material flags, from TMDB keywords |
| `match_score`, `match_status`, `tmdb_id`, `tmdb_title`, `tmdb_release_date` | How each film was matched to TMDB |

### Break-even

A film's production budget leaves out marketing (often about as much again), and theaters keep roughly half of ticket sales. So an ROI above 0 does not mean the studio made money: the usual rule of thumb is that a film needs a worldwide gross of about **2.5x its budget** (ROI 1.5) to break even. The whole app (Outcome predictor, Budget planner) uses this 2.5x line. By that line, 55% of the 2010-2018 films did not break even, compared with 26% that grossed less than their budget.

### Limits of the data

- **Budgets are estimates.** Studios rarely publish real costs, and TMDB figures are entered by contributors, so small films especially can be off.
- **Near-zero grosses and extreme hits.** About 20 films report a worldwide gross under $10,000 on multi-million-dollar budgets (e.g. *American Hero*, 2015: $1M budget, $26 gross), which probably also means "no real box office" but isn't flagged. At the other end, 32 films return more than 20x ROI (*The Gallows*, 2015, about 415x). They're real hits, which is why the app shows medians and caps ROI when averaging.
- **No inflation adjustment.** A $50M budget in 2010 and in 2018 are treated the same.
- **Theatrical box office only.** Streaming, TV and home video income are not included, so some films that "lost money" in theaters may have earned it back later.
- **Mostly wide-release, English-language films.** 97% are in English and 90% list the US as a country of origin, so results say little about foreign, independent or limited-release films.
- **Small groups.** Some genres and ratings (Western, Documentary, G, NC-17) have too few films to trust their results on their own.
- **Older films.** Everything the models learn comes from 2010-2018. The 2022-2024 films do worse on average (median ROI 0.81 vs 1.24), so patterns from the 2010s may be too optimistic today.

This product uses the TMDB API but is not endorsed or certified by TMDB.
