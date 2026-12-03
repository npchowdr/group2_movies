from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from apputil import *
st.set_page_config(page_title="Movie Budgets & ROI by Genre", page_icon="🎬", layout="wide")

cached_load = st.cache_data(load_data)

@st.cache_resource
def train_roi_predictor():

    # Load the TMDB-enriched dataset used by the Random Forest model
    model_data = pd.read_csv(
        Path(__file__).parent / "data" / "movie_roi_tmdb.csv"
    )

    # Keep movies with reported box office
    model_data = model_data[
        model_data["no_reported_box_office"] == False
    ].copy()

    model_data = model_data.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    # Clean certification
    model_data["us_certification"] = (
        model_data["us_certification"]
        .astype("string")
        .str.strip()
        .fillna("Unknown")
    )

    # Convert certification to dummy variables
    certification_columns = pd.get_dummies(
        model_data["us_certification"],
        prefix="cert",
        dtype=int,
    )

    model_data = pd.concat(
        [model_data, certification_columns],
        axis=1,
    )

    # TMDB flag columns
    tmdb_flag_columns = [
        "is_sequel",
        "based_on_book",
        "based_on_true_story",
        "based_on_comic",
        "based_on_video_game",
        "is_remake",
    ]

    for column in tmdb_flag_columns:
        model_data[column] = (
            model_data[column]
            .astype("boolean")
            .fillna(False)
            .astype(int)
        )

    certification_features = list(
        certification_columns.columns
    )

    # Same features as vasundara_random_forest.py
    model_features = [
        "production_budget",
        "month",
        "runtime",
    ] + GENRES + tmdb_flag_columns + certification_features

    # Create bust and breakout targets
    model_data["gross_multiple"] = (
        model_data["worldwide_gross"] /
        model_data["production_budget"]
    )

    model_data["bust"] = (
        model_data["gross_multiple"] < 1
    ).astype(int)

    model_data["breakout"] = (
        model_data["gross_multiple"] >= 6
    ).astype(int)
    # Keep complete rows
    model_df = model_data[
        ["year", "roi", "bust", "breakout"] + model_features
    ].dropna().copy()

    # Same training period as the Random Forest file
    train_df = model_df[
        model_df["year"].between(2010, 2016)
    ].copy()

    X_train = train_df[model_features]
    y_train = train_df["roi"]

    # Same Random Forest settings
    roi_model = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        min_samples_leaf=3,
    )

    roi_model.fit(
        X_train,
        y_train,
    )
    # Bust classifier
    bust_model = RandomForestClassifier(
         n_estimators=300,
         random_state=42,
         min_samples_leaf=3,
         class_weight="balanced",
    )

    bust_model.fit(
        X_train,
        train_df["bust"],
    )

    # Breakout classifier
    breakout_model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        min_samples_leaf=3,
        class_weight="balanced",
    )

    breakout_model.fit(
        X_train,
        train_df["breakout"],
    )

    return (
    roi_model,
    bust_model,
    breakout_model,
    model_features,
    )

# ---------------------------------------------------------------- data source
default_path = Path(__file__).parent / "movie_roi.csv"
with st.sidebar:
    st.header("Data")
    uploaded = st.file_uploader("movie_roi.csv", type="csv",
                                help="Only needed if the CSV isn't next to this script.")
source = uploaded if uploaded is not None else (default_path if default_path.exists() else None)
if source is None:
    st.info("Upload **movie_roi.csv** in the sidebar to get started.")
    st.stop()
df = cached_load(source)

# ---------------------------------------------------------------- controls
with st.sidebar:
    # Shared by every tab
    st.header("Filters")
    years = st.slider("Release years", YEAR_MIN, YEAR_MAX, (YEAR_MIN, YEAR_MAX))
    exclude_no_bo = st.checkbox("Exclude films with no reported box office", value=False,
                                help="97 films in 2010–2018 have a budget but $0 gross.")

    # Budget distribution tabs
    with st.expander("🎬 Budget distribution options", expanded=True):
        genres = st.multiselect("Genres", GENRES, default=DEFAULT_GENRES)
        log_scale = st.toggle("Log budget axis", value=True,
                              help="Budgets are heavily right-skewed; log scale shows the shape far better.")
        style = st.radio("Chart type", ["Density curve", "Histogram", "Both"], horizontal=True)
        height_mode = st.radio("Curve height", ["Normalized (compare shape)", "Scaled by # of films"],
                               help="Normalized: each curve has area 1. Scaled: taller curves = more films.")
        bw_adjust = st.slider("Curve smoothing", 0.3, 2.0, 1.0, 0.1)
        show_medians = st.checkbox("Show median lines", value=True)
        show_all = st.checkbox("Show 'All films' reference curve", value=True)

    # Risk vs. reward tabs
    with st.expander("🎲 Risk vs. reward options", expanded=True):
        min_films = st.slider("Minimum films per genre", 5, 30, 10,
                              help="Genres with fewer films give unreliable volatility estimates.")
        genre_choice = st.selectbox("Spotlight genre", GENRES, index=GENRES.index(DEFAULT_GENRE))

data = filter_data(df, years, exclude_no_bo)
all_budgets = data["production_budget"].to_numpy(float)

# ---------------------------------------------------------------- header
st.title("🎬 Movie Budgets & ROI by Genre")
st.caption(
    f"{len(data):,} films released {years[0]}–{years[1]}. Films with multiple genres "
    "count toward each of their genres, so genre results overlap."
)

# Compute both datasets up front. Instead of st.stop(), problems are shown
# inside the affected tabs so the other section keeps working.
groups = genre_budgets(data, genres) if genres else None
if not genres:
    budget_problem = "Pick at least one genre in the sidebar."
elif not groups:
    budget_problem = "Not enough films for the selected genres and years."
else:
    budget_problem = None

risk = get_genre_risk_reward(data, GENRES, min_films)
risk_problem = ("No genres meet the minimum-films threshold for this year range."
                if risk.empty else None)

# ---------------------------------------------------------------- tabs
(tab_curve, tab_budget_stats,
 tab_risk, tab_extremes, tab_risk_stats, tab_low_budget_breakouts,
 tab_release_month, tab_genre_count, tab_roi, tab_predictor) = st.tabs([
    "📈 Budget curves", "📋 Budget stats",
    "📊 Risk vs. reward", "⭐ Blockbuster vs. bust",
    "📋 ROI stats", "🚀 Low-budget breakouts",
    "📅 Best release month", "🧩 Number of genres",
    "📈 ROI Relationships",
    "🤖 Movie Predictor"
])

# ======================= Budget distribution =======================
with tab_curve:
    if budget_problem:
        st.warning(budget_problem)
    else:
        fig = distribution_figure(
            groups, all_budgets,
            log_scale=log_scale, style=style, scaled=height_mode.startswith("Scaled"),
            bw_adjust=bw_adjust, show_medians=show_medians, show_all=show_all,
        )
        st.plotly_chart(fig, width="stretch")
        if show_medians:
            st.caption("Dashed vertical lines mark each genre's median budget.")

with tab_budget_stats:
    if budget_problem:
        st.warning(budget_problem)
    else:
        stats = summary_stats(groups)
        st.dataframe(
            stats_for_display(stats),
            hide_index=True,
            width="stretch",
            column_config={
                **{c: st.column_config.NumberColumn(c, format="$%.1fM") for c in MONEY_COLS},
                "% under $10M": st.column_config.NumberColumn(format="%.0f%%"),
                "% over $100M": st.column_config.NumberColumn(format="%.0f%%"),
            },
        )

        top, bottom = stats.iloc[0], stats.iloc[-1]
        c1, c2, c3 = st.columns(3)
        c1.metric("Highest median budget", top["Genre"], fmt_money(top["Median"]), delta_color="off")
        c2.metric("Lowest median budget", bottom["Genre"], fmt_money(bottom["Median"]), delta_color="off")
        c3.metric("All films median", fmt_money(float(np.median(all_budgets))))

    # This table covers all genres, so it doesn't depend on the genre selection
    st.subheader("Average budget and standard deviation by genre")
    st.caption("All genres, using the year range and box-office filter from the sidebar.")
    st.dataframe(
        mean_std_table(data),
        hide_index=True,
        width="stretch",
        column_config={
            "Average budget": st.column_config.NumberColumn(format="$%.1fM"),
            "Std deviation": st.column_config.NumberColumn(format="$%.1fM"),
        },
    )

# ========================= Risk vs. reward =========================
with tab_risk:
    if risk_problem:
        st.warning(risk_problem)
    else:
        st.plotly_chart(risk_reward_figure(risk), width="stretch")
        st.caption(
            "Further right = higher average ROI. Lower = more consistent returns; "
            "higher = more boom-or-bust. Bubble size = number of films. Only standout "
            "genres are labeled on the chart — hover any bubble to see the rest."
        )

with tab_extremes:
    subset, biggest, worst = genre_extremes(data, genre_choice)
    st.plotly_chart(extremes_figure(subset, biggest, worst, genre_choice), width="stretch")
    st.caption(f"Every {genre_choice} film by budget and ROI, with the biggest-budget film "
               "and the worst-performing film called out.")
    c1, c2 = st.columns(2)
    c1.metric(f"Biggest {genre_choice} blockbuster", biggest["movie"],
              f"{fmt_money(biggest['production_budget'])} budget, ROI {biggest['roi']:.2f}",
              delta_color="off")
    c2.metric(f"Lowest {genre_choice} ROI", worst["movie"],
              f"{fmt_money(worst['production_budget'])} budget, ROI {worst['roi']:.2f}",
              delta_color="off")
    st.info(
        f"**{biggest['movie']}** ({int(biggest['year'])}) is {genre_choice}'s biggest bet: "
        f"{fmt_money(biggest['production_budget'])} of budget, returning {biggest['roi']:.1f}x. "
        f"**{worst['movie']}** ({int(worst['year'])}) is the cautionary tale: "
        f"{fmt_money(worst['production_budget'])} of budget, and it lost "
        f"{abs(worst['roi']) * 100:.0f}% of that. Same genre, opposite outcomes."
    )

with tab_risk_stats:
    if risk_problem:
        st.warning(risk_problem)
    else:
        st.dataframe(
            risk_reward_table(risk), hide_index=True, width="stretch",
            column_config={
                "Avg ROI": st.column_config.NumberColumn(format="%.2f"),
                "ROI Std Dev": st.column_config.NumberColumn(format="%.2f"),
                "Volatility (CV)": st.column_config.NumberColumn(format="%.2f"),
            },
        )
        most_consistent, most_volatile = risk.iloc[0], risk.iloc[-1]
        c1, c2 = st.columns(2)
        c1.metric("Most consistent genre", most_consistent["genre"],
                  f"CV {most_consistent['coefficient_of_variation']:.2f}", delta_color="off")
        c2.metric("Most unpredictable genre", most_volatile["genre"],
                  f"CV {most_volatile['coefficient_of_variation']:.2f}", delta_color="off")

# ===================== Low-budget breakouts (TH) =====================
with tab_low_budget_breakouts:
    st.subheader("Low-budget breakout finder")
    st.caption("Which low-budget films earned far more than they cost, and what do they have in common? "
               "Set a budget and a genre to see how often that kind of film breaks out.")

    b1, b2, b3 = st.columns(3)
    max_budget = b1.select_slider("Budget cap", BUDGET_STEPS, value=9e6, format_func=fmt_money,
                                  help="Only films made for this much or less count as 'your selection'.")
    breakout_genre = b2.selectbox("Genre", [ALL_GENRES] + GENRES,
                                  help="A film counts toward every genre it is tagged with.")
    multiple = b3.slider("Breakout multiple", 2, 20, 6, format="%dx",
                         help="A film is a breakout if its worldwide gross is at least this many times "
                              "its budget. 6x is the same as ROI >= 5.")

    tagged = breakout_tag(data, max_budget, breakout_genre, multiple)
    s = breakout_summary(tagged)
    if s["films"] == 0:
        label = "films" if breakout_genre == ALL_GENRES else f"{breakout_genre} films"
        st.warning(f"No {label} in the data with a budget of {fmt_money(max_budget)} or less.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Films in your selection", f"{s['films']:,}")
        m2.metric("Breakout rate", f"{s['rate']:.0%}",
                  delta=None if np.isnan(s["rest_rate"])
                  else f"{(s['rate'] - s['rest_rate']) * 100:+.0f} pts vs. all other films",
                  help=f"{s['breakouts']} of {s['films']} grossed at least {multiple}x their budget.")
        m3.metric("Typical return", f"{s['median_multiple']:.1f}x budget",
                  help="Median worldwide gross / budget.")
        m4.metric("Lost money", f"{s['lost_money']:.0%}", help="Share that grossed less than their budget.")
        if s["films"] < 10:
            st.caption(f"Only {s['films']} films match, so these rates are not reliable.")

        st.plotly_chart(breakout_figure(data, max_budget, breakout_genre, multiple), width="stretch")
        st.caption(f"{len(tagged):,} films released {years[0]}–{years[1]} with reported box office "
                   "(films with no reported gross are always left out here). Hover a dot to see the film.")

        with st.expander(f"The {s['breakouts']} breakout films"):
            hits = tagged[tagged["selected"] & tagged["breakout"]].sort_values("multiple", ascending=False)
            st.dataframe(
                hits[["movie", "year", "genres", "production_budget", "worldwide_gross", "multiple"]],
                hide_index=True, width="stretch",
                column_config={
                    "movie": "Film", "year": st.column_config.NumberColumn("Year", format="%d"),
                    "genres": "Genres",
                    "production_budget": st.column_config.NumberColumn("Budget", format="dollar"),
                    "worldwide_gross": st.column_config.NumberColumn("Worldwide gross", format="dollar"),
                    "multiple": st.column_config.NumberColumn("Gross / budget", format="%.1fx"),
                })

# ===================== Release-month seasonality (TH) =====================
with tab_release_month:
    st.subheader("When should you release it?")
    st.caption("When in the year do movies do best, and does each genre have its own best season? "
               "Pick a genre to see how its films performed by release month.")

    r1, r2 = st.columns(2)
    season_genre = r1.selectbox("Genre", [ALL_GENRES] + GENRES, key="season_genre",
                                help="A film counts toward every genre it is tagged with.")
    measure = r2.radio("Measure", list(SEASON_MEASURES), horizontal=True,
                       help="Typical return = median worldwide gross / budget. "
                            "Hit rate = share of films that grossed more than their budget.")

    films = season_films(data, season_genre)
    if films.empty:
        st.warning(f"No {season_genre} films with reported box office in {years[0]}–{years[1]}.")
    else:
        months = season_table(films)
        col = SEASON_MEASURES[measure]
        baseline = films["multiple"].median() if col == "median_multiple" else (films["multiple"] >= 1).mean()
        if col == "hit_rate":
            fmt, vs_year = (lambda v: f"{v:.0%}"), (lambda v: f"{(v - baseline) * 100:+.0f} pts vs. all year")
        else:
            fmt, vs_year = (lambda v: f"{v:.1f}x"), (lambda v: f"{v - baseline:+.1f}x vs. all year")
        trusted = months[months["reliable"]]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Films", f"{len(films):,}")
        if len(trusted) < 2:
            st.caption(f"Fewer than two months have {SEASON_MIN_FILMS}+ films, "
                       "so there is no reliable best or worst month.")
        else:
            best, worst = trusted.loc[trusted[col].idxmax()], trusted.loc[trusted[col].idxmin()]
            m2.metric("Best month", f"{best['month']} · {fmt(best[col])}", vs_year(best[col]))
            m3.metric("Worst month", f"{worst['month']} · {fmt(worst[col])}", vs_year(worst[col]))
        busiest = months.loc[months["films"].idxmax()]
        m4.metric("Busiest month", busiest["month"], f"{busiest['films']} films released", delta_color="off",
                  help="Most crowded release month. Compare it with the best month: they are often not the same.")

        st.plotly_chart(season_figure(months, measure, baseline, season_genre), width="stretch")
        st.caption(f"Orange = better than this genre's year-round value, blue = worse. Gray months have fewer "
                   f"than {SEASON_MIN_FILMS} films and aren't used for best/worst. Films with no reported "
                   "gross are left out. Hover a bar for the top film that month.")

# ===================== Number of genres (TH) =====================
with tab_genre_count:
    st.subheader("Does mixing genres pay off?")
    st.caption("For films tagged with several genres, does the number of genres matter, or only the "
               "primary (first-listed) genre? Switch the measure to compare budget, gross, and return.")

    all_count_films = genre_count_films(data, ALL_GENRES)
    primary_counts = all_count_films["primary_genre"].value_counts()
    primaries = [g for g in GENRES if primary_counts.get(g, 0) >= 30]   # enough films to split 5 ways

    g1, g2 = st.columns(2)
    primary = g1.selectbox("Primary genre", [ALL_GENRES] + primaries, key="count_primary",
                           help="The first genre a film is listed under. Only genres with 30+ films are shown.")
    count_measure = g2.radio("Measure", list(GENRE_COUNT_MEASURES), horizontal=True, key="count_measure")

    count_films = genre_count_films(data, primary)
    if count_films.empty:
        st.warning(f"No films with primary genre {primary} in {years[0]}–{years[1]}.")
    else:
        few = count_films[count_films["genre_count"].isin(["1", "2"])]
        many = count_films[count_films["genre_count"].isin(["4", "5+"])]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Films", f"{len(count_films):,}")
        if len(few) < GENRE_COUNT_MIN_FILMS or len(many) < GENRE_COUNT_MIN_FILMS:
            st.caption(f"Not enough films with both 1–2 and 4+ genres to compare them reliably.")
        else:
            few_budget, many_budget = few["production_budget"].median(), many["production_budget"].median()
            few_gross, many_gross = few["worldwide_gross"].median(), many["worldwide_gross"].median()
            few_return, many_return = few["multiple"].median(), many["multiple"].median()
            c2.metric("Budget, 4+ genres", fmt_money(many_budget),
                      f"{many_budget / few_budget:.1f}x vs. 1–2 genres", delta_color="off")
            c3.metric("Gross, 4+ genres", fmt_money(many_gross),
                      f"{many_gross / few_gross:.1f}x vs. 1–2 genres", delta_color="off")
            c4.metric("Return, 4+ genres", f"{many_return:.1f}x",
                      f"{many_return - few_return:+.1f}x vs. 1–2 genres",
                      help="Typical return = median worldwide gross / budget. Budget and gross deltas are ratios: 4.0x = four times as much.")

        st.plotly_chart(genre_count_figure(genre_count_table(count_films), count_measure, primary),
                        width="stretch")
        st.caption(f"Gray bars have fewer than {GENRE_COUNT_MIN_FILMS} films. Films with no reported gross "
                   "are left out. Hover a bar to see budget, gross, and return together.")

# ------------------------------------------------------------
# ROI Relationship Analysis 
# ------------------------------------------------------------

with tab_roi:

    st.subheader(
        "How Movie Characteristics Relate to ROI"
    )

    st.write(
        "Explore how different movie characteristics relate to ROI. "
        "Movies are divided into four approximately equal groups: "
        "Low, Medium, High, and Very High."
    )

    # --------------------------------------------------------
    # Choose movie characteristic
    # --------------------------------------------------------

    selected_name = st.selectbox(
        "Choose a movie characteristic",
        list(ROI_VARIABLES.keys()),
        key="roi_relationship_variable",
    )

    selected_variable = ROI_VARIABLES[
        selected_name
    ]

    # --------------------------------------------------------
    # NEW 1: Mean vs Median toggle
    # --------------------------------------------------------

    roi_statistic = st.radio(
        "Choose ROI summary statistic",
        ["Median ROI", "Mean ROI"],
        horizontal=True,
        key="roi_statistic_choice",
    )

    # --------------------------------------------------------
    # Create visualization
    # --------------------------------------------------------

    fig, correlation, summary, movie_count = (
        roi_relationship_figure(
            df,
            selected_variable,
            selected_name,
            roi_statistic,
        )
    )

    st.plotly_chart(
        fig,
        width="stretch",
    )

    # --------------------------------------------------------
    # Main metrics
    # --------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Pearson correlation (r)",
            f"{correlation:.3f}",
        )

    with col2:
        st.metric(
            "Movies analyzed",
            f"{movie_count:,}",
        )

    # --------------------------------------------------------
    # NEW 2, 3, 4: Quick analysis
    # --------------------------------------------------------

    comparison = roi_comparison_metrics(
        summary,
        roi_statistic,
    )

    strongest_name, strongest_r = (
        strongest_roi_relationship(df)
    )

    st.subheader("Quick Analysis")

    col3, col4, col5 = st.columns(3)

    # Strongest relationship
    with col3:
        st.metric(
            "Strongest ROI Relationship",
            strongest_name,
            f"r = {strongest_r:.3f}",
        )

    # Highest ROI group
    with col4:
        st.metric(
            f"Highest {roi_statistic} Group",
            comparison["highest_group"],
            f"{comparison['highest_roi']:.2f} ROI",
        )

    # Low to Very High change
    with col5:
        st.metric(
            "Low → Very High ROI Change",
            f"{comparison['roi_change']:+.2f}",
        )

    # --------------------------------------------------------
    # Key Insight
    # --------------------------------------------------------

    st.subheader("Key Insight")

    insight = roi_key_insight(
        summary,
        correlation,
        selected_name,
        roi_statistic,
    )

    st.info(insight)

    # --------------------------------------------------------
    # Quartile ranges
    # --------------------------------------------------------

    st.subheader(
        f"{selected_name} Group Ranges"
    )

    st.write(
        "The ranges below show what Low, Medium, High, "
        "and Very High represent for the selected characteristic."
    )

    range_table = create_range_table(
        summary,
        selected_name,
    )

    st.dataframe(
        range_table,
        width="stretch",
        hide_index=True,
    )

    st.caption(
        "Each level contains approximately 25% of the movies. "
        "Hover over the graph to see the value range, median ROI, "
        "mean ROI, and number of movies in each group."
    )

    st.caption(
        "The Pearson correlation and strongest relationship "
        "are calculated using the movies remaining after the "
        "current Streamlit filters."
    )
    # ============================================================
# Movie Performance Predictor - Vasundara
# ============================================================

with tab_predictor:

    st.subheader("🎬 Movie Performance Predictor")

    st.write(
        "Enter pre-release movie characteristics to estimate "
        "ROI, bust risk, and breakout potential."
    )

    col1, col2 = st.columns(2)

    with col1:

        prediction_budget = st.number_input(
            "Production Budget ($)",
            min_value=100000,
            max_value=500000000,
            value=30000000,
            step=1000000,
        )

        prediction_runtime = st.number_input(
            "Runtime (minutes)",
            min_value=60,
            max_value=240,
            value=110,
        )

        prediction_month = st.selectbox(
            "Release Month",
            list(range(1, 13)),
        )

        prediction_genre = st.selectbox(
            "Primary Genre",
            GENRES,
        )

    with col2:

        prediction_certification = st.selectbox(
            "Certification",
            [
                "G",
                "PG",
                "PG-13",
                "R",
                "NC-17",
                "NR",
                "Unknown",
            ],
        )

        prediction_sequel = st.checkbox("Sequel")
        prediction_remake = st.checkbox("Remake")
        prediction_book = st.checkbox("Based on a Book")
        prediction_true_story = st.checkbox("Based on a True Story")
        prediction_comic = st.checkbox("Based on a Comic")
        prediction_video_game = st.checkbox("Based on a Video Game")

    predict_button = st.button(
        "Predict Movie Performance",
        type="primary",
    )
    # --------------------------------------------------------
# Prepare movie input
# --------------------------------------------------------

movie_input = {
    "production_budget": prediction_budget,
    "month": prediction_month,
    "runtime": prediction_runtime,
}

# Genre features
for genre in GENRES:
    movie_input[genre] = (
        1 if genre == prediction_genre else 0
    )

# Movie characteristic features
movie_input["is_sequel"] = int(prediction_sequel)
movie_input["based_on_book"] = int(prediction_book)
movie_input["based_on_true_story"] = int(prediction_true_story)
movie_input["based_on_comic"] = int(prediction_comic)
movie_input["based_on_video_game"] = int(prediction_video_game)
movie_input["is_remake"] = int(prediction_remake)

# Certification features
certifications = [
    "G",
    "NC-17",
    "NR",
    "PG",
    "PG-13",
    "R",
    "Unknown",
]

for certification in certifications:
    column_name = f"cert_{certification}"

    movie_input[column_name] = (
        1 if certification == prediction_certification else 0
    )

# --------------------------------------------------------
# Show prepared input when button is clicked
# --------------------------------------------------------
if predict_button:

    # Load the trained models
    (
        roi_model,
        bust_model,
        breakout_model,
        roi_features,
    ) = train_roi_predictor()

    # Convert the user's movie information into a DataFrame
    movie_input_df = pd.DataFrame(
        [movie_input]
    )

    # Make sure the input columns match the model training columns
    movie_input_df = movie_input_df.reindex(
        columns=roi_features,
        fill_value=0,
    )

    # --------------------------------------------------------
    # Predictions
    # --------------------------------------------------------

    # Predict ROI
    predicted_roi = roi_model.predict(
        movie_input_df
    )[0]

    # Convert predicted ROI into gross multiple
    gross_multiple = predicted_roi + 1

    # Estimate worldwide gross in dollars
    estimated_gross = (
        prediction_budget * gross_multiple
    )

    # Predict bust probability
    bust_probability = bust_model.predict_proba(
        movie_input_df
    )[0, 1]

    # Predict breakout probability
    breakout_probability = breakout_model.predict_proba(
        movie_input_df
    )[0, 1]

    # --------------------------------------------------------
    # Display prediction results
    # --------------------------------------------------------

    st.success(
        "Movie performance prediction completed."
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Predicted ROI",
        f"{predicted_roi:.2f}",
    )

    col2.metric(
        "Estimated Worldwide Gross",
        f"${estimated_gross / 1_000_000:.1f}M"
    )

    col3.metric(
        "Bust Probability",
        f"{bust_probability:.1%}",
    )

    col4.metric(
        "Breakout Probability",
        f"{breakout_probability:.1%}",
    )

    # --------------------------------------------------------
    # Prediction Summary
    # --------------------------------------------------------

    st.subheader(
        "Prediction Summary"
    )

    st.write(
        f"The model estimates a worldwide gross of approximately "
        f"**{gross_multiple:.2f}× the production budget**."
    )

    # Bust risk interpretation
    if bust_probability >= 0.50:

        st.warning(
            "This movie has a relatively high predicted bust risk."
        )

    elif bust_probability >= 0.30:

        st.info(
            "This movie has a moderate predicted bust risk."
        )

    else:

        st.success(
            "This movie has a relatively low predicted bust risk."
        )

    # Breakout potential interpretation
    if breakout_probability >= 0.50:

        st.success(
            "The model shows strong breakout potential."
        )

    elif breakout_probability >= 0.25:

        st.info(
            "The movie shows some breakout potential."
        )

    else:

        st.write(
            "The model predicts relatively low breakout potential."
        )

    # Model disclaimer
    st.caption(
        "These predictions are estimates based on historical movie data "
        "and should be used for comparison and exploration, not as guaranteed outcomes."
    )