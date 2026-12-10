# Movie Investment Explorer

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

- **Outcomes:** Bust is a gross under 2.5x the budget (ROI below 1.5; see [Break-even](#break-even)). Breakout is ROI of 5 or more (it grossed 6x its budget or more). Middle is everything in between.
- **Inputs, all known before release:** budget, genres, release month, US rating, runtime, sequel or franchise, and source material (book, comic, true story, video game, remake).
- **Model:** the average of a logistic regression and a random forest, trained on 2,184 films: 1,450 from 2010-2018 (original dataset) and 734 from 2019 and 2022-2024 (TMDB). 2020-2021 are left out because theaters were closed or limited.
- **ROI numbers:** Typical ROI is what a middle-of-the-road film like this earns. Expected ROI is the average return, each outcome's chance times that outcome's average ROI, with hits capped at +3,000% so one mega-hit can't distort it. Typical ROI is the steadier number, because a few blockbusters swing the average.
- **Testing:** for each year from 2014 to 2018, the model trained only on earlier films and predicted that year. It ranked busts better than a budget-and-genre-only model (AUC 0.70 vs 0.65) and gave better probabilities than a flat guess (log loss 0.919 vs 1.011). On 183 films from 2025 it never saw, it predicted 53% busts against 54% actual (bust AUC 0.67). January-August 2026 is shown in the app as provisional, since its box office isn't final. Typical ROI missed by 3.21 on average, compared with 3.34 for always guessing the median.
- **Limits:** these are rough odds, not predictions. The model doesn't use cast, director or marketing spend, and its films after 2018 are the top-grossing ones TMDB lists, which leans toward hits.


## Algorithm description

The app has three main algorithms: one that builds the dataset, one that predicts outcomes, and one that simulates a studio's year. The other tabs use summary statistics. The logic is in `apputil.py`, which has no Streamlit calls so it can be tested on its own.

- **Matching films to TMDB (`tmdb_enrich.py`):** Each film is matched to The Movie Database by searching its title, then scoring each candidate: 50% title similarity, 20% release date, 20% vote count, 10% language. The best match is kept and labeled `exact`, `likely` or `check`. A film counts as a sequel only if earlier films in its franchise came out first, so the model doesn't learn from the future.

- **Outcome predictor:** The chances of bust, middle and breakout are the average of two models: a logistic regression (scaled and shrunk so it doesn't overfit) and a random forest (300 trees). Typical ROI averages a Ridge regression and a random forest that predict log(gross / budget). Expected ROI is the outcome chances times each outcome's average ROI, with hits capped at +3,000%. It is tested by training on earlier years only and predicting each year from 2014 to 2018, and on 2025 films after training through 2024.

- **Budget planner:** Ten film types are defined by rules, such as genre and budget range. For each type, the app simulates 4,000 years by drawing real gross / budget results from films of that type. It then builds about 3,000 random slates that fit the budget and picks the best one for each risk level: Conservative (fewest losing years), Balanced (best typical year) or Aggressive (best good year). Edited slates are scored the same way.

- **Other tabs:** Budget curves use a Gaussian kernel density estimate. Risk & reward uses mean ROI, standard deviation and coefficient of variation by genre, plus quartile groups and Pearson correlation. Breakouts & timing uses gross / budget multiples, medians and hit rates, and grays out groups with fewer than 5 films.

**Limits:** Predictions are rough odds, not forecasts.

## Data description

### Sources

| File | Contents |
| --- | --- |
| `movie_roi.csv` | Our cleaned version of `final_dataset.csv` from [ntdoris/movie-revenue-analysis](https://github.com/ntdoris/movie-revenue-analysis): budgets and grosses from the [Numbers API](https://github.com/api-evangelist/numbers-api) joined with TMDB genres, popularity, ratings and language on year + title. 1,602 films (1946-2019), 38 columns. |
| `data/movie_roi_tmdb.csv` | The same films plus runtime, US rating, franchise, cast, crew, keywords and source material from [TMDB](https://www.themoviedb.org/), added by `tmdb_enrich.py`. Matches: 1,488 exact, 54 likely, 3 manual, 2 none. |
| `data/recent_films_tmdb.csv` | 534 top-grossing 2022-2024 films from TMDB with a budget and revenue, pulled by `tmdb_recent.py`. Test set only. |
| `data/films_2019_2026_tmdb.csv` | 1,386 top-grossing 2019-2026 films from TMDB with a budget and revenue, pulled by `tmdb_recent.py`. The Outcome predictor trains on 2019 and 2022-2024 and tests on 2025 and January-August 2026; the planner compares against 2022-2024. |

### Cleaning

| Problem | Films | Fix |
| --- | --- | --- |
| Leftover index column (`Unnamed: 0`) | all | Dropped |
| Exact duplicate rows | 147 | Dropped |
| Film matched to two TMDB records | 10 | Kept the match with more votes |
| No TMDB genre | 8 | Labeled "Unknown" |
| Worldwide gross of $0 (never tracked, often streaming-only) | 98 | Flagged `no_reported_box_office`; ROI, profit and margin set to missing |
| `genre_list` duplicated the genre columns | all | Dropped |
| `release_date` stored as text | all | Converted to a date |

Raw file: 1,759 films, 39 columns. Cleaned: 1,602 films, 38 columns. Profit, `pct_foreign` and release dates were checked on every row.

### What the app uses

| | 2010-2018 films |
| --- | --- |
| Films | 1,547 with a budget (124-206 per year); 1,450 with box office, used by the Budget planner and, with 734 newer films, the Outcome predictor |
| Production budget | $20K to $410.6M, median $20M |
| Worldwide gross | Median $46.8M |
| ROI (profit / budget) | Median 1.24, mean 2.97 |
| Grossed less than budget | 26% |
| Under break-even (2.5x budget) | 55% |
| Breakout (6x budget) | 15% |
| Most common genres | Drama 728, Comedy 514, Thriller 445, Action 411 |
| Least common genres | Music 41, Documentary 25, Western 21 |
| US rating | R 648, PG-13 560, PG 202, G 15, NR 44, NC-17 2, missing 76 |
| Sequels / franchise films | 197 |
| English-language | 97% |

### Key columns

| Column | Meaning |
| --- | --- |
| `movie`, `year`, `month`, `release_date` | Title and release date |
| `production_budget` | Cost to make the film in USD, not inflation-adjusted, no marketing |
| `domestic_gross`, `foreign_gross`, `worldwide_gross` | Box office in USD; worldwide = domestic + foreign |
| `profit`, `roi` | Worldwide gross minus budget; profit / budget |
| `profit_margin`, `pct_foreign` | Profit / gross; foreign share of gross |
| `popularity`, `vote_average`, `vote_count` | TMDB popularity and ratings |
| `original_language`, `genres` | Language code; comma-separated genres |
| `Action` ... `Western` | One 0/1 column per genre (TV Movie dropped by the app: 3 films) |
| `no_reported_box_office` | Budget but no box office figure |
| `runtime`, `us_certification` | Minutes; US rating |
| `franchise`, `franchise_earlier_films`, `is_sequel` | TMDB collection, earlier films in it, sequel flag |
| `director`, `top_cast`, `production_companies`, `origin_country`, `keywords` | Credits and keywords, separated by `\|` |
| `based_on_book`, `based_on_true_story`, `based_on_comic`, `based_on_video_game`, `is_remake` | Source material flags |
| `match_score`, `match_status`, `tmdb_id`, `tmdb_title`, `tmdb_release_date` | TMDB match details |

### Break-even

Budgets leave out marketing, and theaters keep about half of ticket sales, so a film needs roughly 2.5x its budget (ROI 1.5) to break even. The Outcome predictor and Budget planner both use this line.

### Limits

- Budgets are estimates, and TMDB figures are user-entered.
- About 20 films report under $10,000 gross on multi-million budgets but aren't flagged; 32 films exceed 20x ROI.
- No inflation adjustment.
- Theatrical box office only; streaming and home video are excluded.
- 97% English-language and 90% US-made, so results say little about foreign or limited releases.
- Small groups (Western, Documentary, G, NC-17) have too few films to trust on their own.
- The analysis tabs and planner learn from 2010-2018; 2022-2024 films did worse (median ROI 0.81 vs 1.24). The predictor trains through 2024, but its newer films come from TMDB's top-grossing lists.

## Ethical concerns

The app is built to help someone decide where film money goes, and it is published publicly, so anyone
can use it: students, aspiring filmmakers, small investors and studio staff. People who make funding
decisions control jobs, careers and which stories get told. Many public users will also have less context
than we do about what the numbers mean. So the app's mistakes and blind spots matter outside the app.
The main risks fall into four groups.

### 1. The data was not collected for this purpose

- **Where it comes from.** Budgets and grosses come from The Numbers (via a public GitHub project), and
  everything else comes from TMDB, where contributors enter the data. Neither source was built to
  represent all films. They track films that got a theatrical release and attracted enough interest for
  someone to record them.
- **Who is missing.** The data is 97% English-language and 90% US-made. Films that never reached theaters
  are missing completely, and 97 films with no reported box office are left out of the models. 89 of
  those 97 cost $15M or less, so cheap films look safer than they are (survivorship bias).
- **What types of movies have little data.** Documentaries, Westerns, non-English films, and G, NR and NC-17 films have too few
  examples for reliable results (see issues #19 and #20).
- **When it is from.** The analysis tabs and planner learn from 2010-2018. In 2022-2024 the median ROI fell from 1.24
  to 0.81, so their success rates are probably too optimistic today (see issue #21). The predictor now trains
  through 2024 and is tested on 2025.

**Mitigation:** the README documents the sources, cleaning, coverage and limits, and filtered views gray
out or warn about small groups. Because the README is not enough on its own for public users:
- The app itself should say which years and films it covers. The predictor and planner now show the years
  they use and how they hold up on newer films; the mostly English-language, US coverage is not shown yet.
- The predictor and planner should show a warning when a user picks a group with too little data.
- Results should be reported by group. Results on newer films are now shown (2022-2024 in the planner,
  2025-2026 in the predictor).


### 2. The models can push decisions toward the same kinds of films

- **Self-reinforcing patterns.** The models reward what earned the most money in the past: franchises,
  sequels, low-budget horror. If studios followed them, original, mid-budget, non-English and niche films
  would get even less funding. That narrows what audiences see and who gets hired.
- **A distorted planner.** The Budget planner currently fills the "most films of one type" limit with
  low-budget horror in most settings. This partly comes from how it simulates films: a $100K hit's
  417x return is applied to a $5M film. It does not show that horror is a better choice.
- **Unequal accuracy.** The predictor ranks busts reasonably well overall (AUC 0.73), but it is weaker for
  small and original films. Independent filmmakers are the users most likely to try the public app on
  exactly those films.

**Mitigation:** the predictor and planner say they use only pre-release information and treat their
results as rough odds. The planner caps films per type and models good and bad industry years. Before
release, the planner's scaling should be fixed so tiny budgets don't drive the recommendations. If that
can't be done in time, the planner should be labelled as experimental. After release, accuracy should be
reported by budget size and originality.

### 3. The interface can look more certain than it is

- **Precise-looking numbers.** A result like "Bust 23%" or a single "Recommended slate" can feel exact,
  and people tend to trust a number from a computer more than it deserves (automation bias). The odds
  come from about 1,450 films and change with small input changes. Public users who don't read the
  captions or the README are the most likely to take them literally.
- **Loaded labels.** Words like "bust", "worst-performing" and "cautionary tale" are attached to real,
  named films. That can look like a judgement of the people who made them. In a public app, those
  people can see it. Box office ROI ignores streaming, awards, cultural value, and whether a film was
  ever meant to be a commercial hit.
- **Hidden assumptions.** The 2.5x break-even line, the 6x breakout line and the four rating groups are
  our choices. Different choices give different answers.

**Mitigation:** captions explain each measure, break-even is shown on the charts, and the predictor shows
base rates next to every prediction. Before release:
- Replace "cautionary tale" and "bust" with neutral wording such as "lowest ROI" wherever a real film is
  named.
- Show ranges, not just single percentages.
- Make the planner's result read as "one example slate", not "the recommended slate".


This product uses the TMDB API but is not endorsed or certified by TMDB.


## Tools Used

## Tools Used

- **Python** – Used as the main programming language for data processing, analysis, machine learning, and application development.
- **Streamlit** – Used to build the interactive web application and display predictions, filters, metrics, and visualizations.
- **Pandas** – Used for loading, cleaning, filtering, transforming, and analyzing the movie datasets.
- **NumPy** – Used for numerical calculations and array-based operations throughout the analysis.
- **Plotly** – Used to create interactive charts and visualizations for the Streamlit application.
- **scikit-learn** – Used to build and evaluate machine-learning models such as Logistic Regression, Random Forest, and Ridge Regression.
- **TMDB API** – Used to enrich the movie dataset with additional information such as runtime, certification, franchise information, and other movie-related metadata.
- **Requests** – Used to retrieve movie information from the TMDB API during the data-enrichment process.
- **Git and GitHub** – Used for version control, branch management, pull requests, issue tracking, and team collaboration.