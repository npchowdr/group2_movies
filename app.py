from pathlib import Path
 
import numpy as np
import pandas as pd
import streamlit as st
 
from apputil import *
st.set_page_config(page_title="Movie Investment Explorer", page_icon="🎬", layout="wide")
 
 
# ---------------------------------------------------------------- background image
@st.cache_data
def _background_b64(path):
    import base64
    return base64.b64encode(Path(path).read_bytes()).decode()
 
 
_bg_path = Path(__file__).parent / "black_background_image.jpg"
# How much to dim the background image: 0 = full-strength image, 1 = solid black.
BG_DIM = 0.8
if _bg_path.exists():
    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: linear-gradient(rgba(14, 17, 23, {BG_DIM}), rgba(14, 17, 23, {BG_DIM})),
                              url("data:image/jpeg;base64,{_background_b64(str(_bg_path))}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}
        [data-testid="stHeader"] {{ background: transparent; }}
        </style>
        """,
        unsafe_allow_html=True,
    )
 
 
cached_load = st.cache_data(load_data)
cached_outcome_films = st.cache_data(load_outcome_films)
cached_outcome_model = st.cache_resource(train_outcome_model)   # trained once, reused on every rerun


# Budget planner. Both functions take only small values, so Streamlit's cache check on each rerun
# is instant (passing the large simulated-years array in would make it re-check ~2 MB every time).
@st.cache_resource
def planner_setup(path: str, market_strength: float):
    """Film types table, their typical costs, and the simulated years (shared, read-only)."""
    films = cached_outcome_films(path)
    film_types, multiples = planner_types(films)
    draws = planner_draws(multiples, market_factors(films).to_numpy(), market_strength)
    return film_types, film_types["Cost"].to_numpy(float), draws


@st.cache_data
def planner_recommend(path: str, market_strength: float, budget: float, max_type: int,
                      max_films: int, breakeven: float):
    _, costs, draws = planner_setup(path, market_strength)
    return recommend_slates(costs, draws, budget, max_type, max_films, breakeven)


NEW_FILE = Path(__file__).parent / "data" / "films_2019_2026_tmdb.csv"   # newer films, from tmdb_recent.py


@st.cache_data
def cached_recent_films(path: str):
    """The 2022-2024 films for the planner's comparison column, or None if the file is missing or broken."""
    try:
        return load_outcome_films(path, (RECENT_MIN, RECENT_MAX))
    except DataError:
        return None


@st.cache_data
def cached_training_films(base_path: str, new_path: str):
    """Outcome predictor training films (2010-2024 without 2020-2021) and its test sets (2025, 2026 Jan-Aug).
    Falls back to 2010-2018 with no test sets if the newer file is missing or broken."""
    try:
        return load_training_films(base_path, new_path), load_test_films(new_path)
    except DataError:
        return cached_outcome_films(base_path), None


@st.cache_data
def held_out_bust_auc(path: str) -> float:
    """The current model's bust AUC on 2014-2018 films it wasn't trained on (5 rolling fits, so cached)."""
    return float(evaluate_outcome_model(cached_outcome_films(path))["Bust AUC"].iloc[-1])


def tmdb_file_error(path) -> str | None:
    """None if the TMDB-enriched file loads, otherwise a message saying what's wrong with it."""
    try:
        cached_outcome_films(path)
    except DataError as e:
        return f"{e} It should be data/movie_roi_tmdb.csv, next to this script."
    return None


def signed_money(v: float) -> str:
    return ("+" if v >= 0 else "-") + fmt_money(abs(v))
 
# ---------------------------------------------------------------- data source
# The data ships with the app; there is no uploader, so visitors can't send files to the server.
data_path = Path(__file__).parent / "movie_roi.csv"
try:
    df = cached_load(data_path)
except DataError as e:
    st.error(f"{e} It should be in the same folder as app.py.")
    st.stop()
 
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
st.title("🎬 Movie Investment Explorer")
st.caption(
    f"Sidebar filters apply to the Budgets, Risk & reward, and Breakouts & timing tabs: "
    f"{len(data):,} films released {years[0]}–{years[1]}. Films with multiple genres "
    "count toward each of their genres, so genre results overlap. The outcome predictor and "
    "budget planner always use every film from "
    f"{YEAR_MIN}–{YEAR_MAX}."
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
# Fewer tabs, so there is less clicking: related views share a tab and read top to bottom.
# The old per-view names are kept as aliases, so each section below still says which tab it lives in.
tab_predictor, tab_planner, tab_budgets, tab_risk_reward, tab_timing = st.tabs([
    "🔮 Outcome predictor", "🗓️ Budget planner", "💰 Budgets", "⚖️ Risk & reward", "🚀 Breakouts & timing",
])
tab_curve = tab_budget_stats = tab_budgets
tab_risk = tab_extremes = tab_risk_stats = tab_roi = tab_risk_reward
tab_low_budget_breakouts = tab_release_month = tab_genre_count = tab_timing
 
# ===================== Outcome predictor =====================
with tab_predictor:
    st.subheader("Movie outcome predictor")
    st.markdown(
        f"Describe a movie idea and see the odds that it **busts** (loses money: grosses less than "
        f"{BREAKEVEN_MULTIPLE:g}x its budget, once marketing and the theaters' cut are counted), lands in the "
        "**middle**, or is a **breakout** (grosses 6x its budget or more)."
    )
    outcome_file = Path(__file__).parent / "data" / "movie_roi_tmdb.csv"
    outcome_error = tmdb_file_error(outcome_file)
    if outcome_error:
        st.error(f"The predictor can't load its data. {outcome_error}")
    else:
        # Trained on every film from 2010-2024 except 2020-2021, so the sidebar filters don't change it.
        outcome_films, test_sets = cached_training_films(str(outcome_file), str(NEW_FILE))
        outcome_model = cached_outcome_model(outcome_films)
        train_years = (f"{YEAR_MIN}–{int(outcome_films['year'].max())}"
                       + (" (without 2020–2021)" if test_sets is not None else ""))
 
        inputs, results = st.columns([1, 1.25], gap="large")
        with inputs:
            pred_budget = st.slider("Production budget (millions of dollars)", 1, 400, 60, key="pred_budget")
            pred_genres = st.multiselect("Genres", GENRES, default=["Action", "Adventure"], key="pred_genres")
            m1, m2 = st.columns(2)
            pred_month = m1.selectbox("Release month", OUTCOME_MONTHS, index=6, key="pred_month")
            pred_rating = m2.selectbox("Rating", OUTCOME_RATINGS, index=2, key="pred_rating")
            pred_runtime = st.slider("Runtime (minutes)", 70, 200, 115, key="pred_runtime")
            pred_sequel = st.toggle("Sequel or part of a franchise", value=False, key="pred_sequel")
            pred_sources = st.multiselect("Based on", list(OUTCOME_SOURCES), key="pred_sources",
                                          help="Leave empty for an original story.")
 
        pred_idea = (pred_budget, pred_genres, OUTCOME_MONTHS.index(pred_month) + 1,
                     pred_rating, pred_runtime, pred_sequel, pred_sources)
        pred_probs = predict_outcomes(outcome_model, *pred_idea)
        pred_typical, pred_expected = predict_returns(outcome_model, *pred_idea)
        with results:
            for col, label, prob in zip(st.columns(3), OUTCOME_LABELS, pred_probs):
                col.metric(label, f"{prob:.0%}")
            typical_col, expected_col = st.columns(2)
            typical_col.metric(
                "Typical ROI", f"{pred_typical:+.0%}",
                help="ROI = profit ÷ budget, so +100% means the film earned its budget back again as profit "
                     "(it grossed 2x its budget). This is the middle-of-the-road result for a film like this.")
            expected_col.metric(
                "Expected ROI", f"{pred_expected:+.0%}",
                help="The average return: each outcome's chance times that outcome's average ROI. It is higher "
                     "than the typical ROI because rare breakouts pull the average up (a single mega-hit is "
                     "capped at +3,000% so it can't distort the average).")
            st.caption((
                f"On a ${pred_budget}M budget, that is about {fmt_profit_millions(pred_typical * pred_budget)} profit "
                f"for a typical film and {fmt_profit_millions(pred_expected * pred_budget)} on average, "
                "lifted by the chance of a breakout.").replace("$", "\\$"))   # escape $ so Streamlit doesn't read math
            st.plotly_chart(outcome_figure(pred_probs), width="stretch")
 
        base = outcome_base_rates(outcome_films)
        st.caption(
            f"For reference, across all films from {train_years}: {base[0]:.0%} busted, "
            f"{base[1]:.0%} landed in the middle, {base[2]:.0%} were breakouts. The model only uses what "
            "a studio knows before release (budget, genre, release month, rating, runtime, sequel status "
            "and source material), so treat these as rough odds, not predictions. The typical ROI is the steadier "
            "number; the expected ROI swings with a few big hits."
        )

        if test_sets is not None:
            check = recent_check(outcome_model, outcome_films, test_sets, held_out_bust_auc(str(outcome_file)))
            _, test, provisional = check.columns
            st.info(
                f"Tested on {check.loc['Films', test]:.0f} films from {TEST_YEAR} the model never saw: "
                f"{check.loc['Bust rate', test]:.0%} busted against {check.loc['Predicted bust rate', test]:.0%} "
                f"predicted. Early {PROVISIONAL_YEAR} films are busting more often "
                f"({check.loc['Bust rate', provisional]:.0%}), partly because their box office isn't final yet."
            )
            with st.expander(f"How the model holds up on {TEST_YEAR}–{PROVISIONAL_YEAR} films"):
                shown = check.copy().astype(object)
                for row in shown.index:
                    shown.loc[row] = [("—" if pd.isna(v) else f"{v:.0%}" if "rate" in row
                                       else f"{v:.2f}" if row != "Films" else f"{v:,.0f}") for v in check.loc[row]]
                st.dataframe(shown, width="stretch")
                st.caption(
                    f"The model trains on {train_years} and never sees {TEST_YEAR} or {PROVISIONAL_YEAR}. "
                    "2020–2021 are left out because theaters were closed or limited. Bust AUC is how well it ranks "
                    f"busts (0.5 = coin flip); the training value is from testing each year 2014–{YEAR_MAX} on "
                    f"films it wasn't trained on. {PROVISIONAL_YEAR} counts only January–August releases and is "
                    "provisional, since TMDB box office for recent films is updated late. Films after "
                    f"{YEAR_MAX} are the top-grossing ones TMDB lists, which leans toward hits."
                )

# ===================== Studio budget planner (TH) =====================
with tab_planner:
    st.subheader("Studio budget planner")
    st.markdown(
        "Split a year's production budget across **types of films** and see the range of years that "
        "slate could have. Pick a risk level for a recommended slate, then change the number of films "
        "of each type in the table to try your own."
    )
    planner_file = Path(__file__).parent / "data" / "movie_roi_tmdb.csv"
    planner_error = tmdb_file_error(planner_file)
    if planner_error:
        st.error(f"The planner can't load its data. {planner_error}")
    else:
        # Uses every 2010-2018 film with reported box office, so the sidebar filters don't change it.
        p1, p2, p3 = st.columns([1.2, 1, 1.2])
        plan_budget = p1.slider("Annual production budget (millions of dollars)", 50, 2000, 500, 25,
                                key="plan_budget") * 1e6
        plan_risk = p2.radio("Risk level", list(PLANNER_RISK_LEVELS), index=1, key="plan_risk",
                             help="Conservative: lowest chance of losing money. Balanced: best typical "
                                  "year. Aggressive: best good year (the best 1 in 10).")
        plan_breakeven = PLANNER_BREAKEVEN
        p3.markdown(f"**Break even at {plan_breakeven:g}x budget**",
                    help="Production budget leaves out marketing (often as much again), and theaters keep "
                         f"about half the box office. {plan_breakeven:g}x is a common rule of thumb for the "
                         "gross a film needs to actually make money.")
        p3.caption("A slate loses money if its box office gross is less than "
                   f"{plan_breakeven:g} times what it spent.")
        with st.expander("More settings"):
            l1, l2, l3 = st.columns(3)
            plan_max_type = l1.slider("Most films of one type", 1, 5, 3, key="plan_max_type",
                                      help="Stops the planner from making ten horror films: audiences "
                                           "and release dates for one kind of film run out.")
            plan_max_films = l2.slider("Most films in the year", 4, 25, 15, key="plan_max_films",
                                       help="Large studios release roughly 10 to 25 films a year.")
            market_label = l3.radio(
                "Good and bad years for the whole industry", list(PLANNER_MARKET), key="plan_market",
                help=f"Some years every film does better or worse. In {YEAR_MIN}–{YEAR_MAX} the typical "
                     "film's return ranged from 18% below to 16% above normal. Each simulated year borrows "
                     "one real year's swing and applies it to every film. 'Twice as strong' imagines "
                     "rougher years than our data has.")
        plan_market = PLANNER_MARKET[market_label]

        planner_path = str(planner_file)
        film_types, type_costs, type_draws = planner_setup(planner_path, plan_market)
        recs = planner_recommend(planner_path, plan_market, plan_budget, plan_max_type,
                                 plan_max_films, plan_breakeven)
        if recs is None:
            st.warning(f"No film type costs {fmt_money(plan_budget)} or less.")
        else:
            def slate_text(slate):
                return ", ".join(f"{n} {name.lower()}" for name, n in zip(film_types["Film type"], slate) if n)

            rec_returns = {risk: slate_returns(s, type_costs, type_draws, plan_budget)[:, 0]
                           for risk, s in recs.items()}
            rec_stats = {risk: slate_summary(r, plan_breakeven) for risk, r in rec_returns.items()}

            st.markdown(f"**Recommended slate ({plan_risk}):** {slate_text(recs[plan_risk])}. "
                        f"Out of a few thousand possible slates, this one has "
                        f"{PLANNER_RISK_LEVELS[plan_risk][1]}.")

            # Editable slate: starts at the recommendation, and resets when any setting above changes.
            recent = cached_recent_films(str(NEW_FILE))
            recent_bust = (planner_types(recent)[0]["Bust"].to_numpy() * 100 if recent is not None
                           else np.full(len(film_types), np.nan))
            editor = film_types.assign(**{"Cost": film_types["Cost"] / 1e6, "Bust": film_types["Bust"] * 100,
                                          "Recent bust": recent_bust,
                                          "Breakout": film_types["Breakout"] * 100, "Films planned": recs[plan_risk]})
            editor = editor[["Film type", "Films planned", "What counts", "Cost", "Typical return",
                             "Bust", "Recent bust", "Breakout", "Films"]]
            edited = st.data_editor(
                editor, hide_index=True, width="stretch",
                key=f"plan_editor_{plan_budget}_{plan_risk}_{plan_max_type}_{plan_max_films}_{plan_breakeven}"
                    f"_{plan_market}",
                disabled=[c for c in editor.columns if c != "Films planned"],
                column_config={
                    "Films planned": st.column_config.NumberColumn(
                        min_value=0, max_value=PLANNER_MAX_PER_TYPE, step=1, format="%d",
                        help="Change these to try your own slate."),
                    "Cost": st.column_config.NumberColumn("Typical cost", format="$%.1fM",
                                                          help="Median budget of real films of this type."),
                    "Typical return": st.column_config.NumberColumn(format="%.1fx",
                                                                    help="Median worldwide gross / budget."),
                    "Bust": st.column_config.NumberColumn("Bust rate (2010-18)", format="%.0f%%",
                                                          help=f"Share that grossed less than {BREAKEVEN_MULTIPLE:g}x their budget."),
                    "Recent bust": st.column_config.NumberColumn(
                        f"Bust rate ({RECENT_MIN % 100}-{RECENT_MAX % 100})", format="%.0f%%",
                        help=f"The same rate for {RECENT_MIN}–{RECENT_MAX} films of this type. The simulation "
                             f"doesn't use these; compare them with the {YEAR_MIN}–{YEAR_MAX} rate to see "
                             "which types have changed."),
                    "Breakout": st.column_config.NumberColumn("Breakout rate", format="%.0f%%",
                                                              help="Share that grossed 6x their budget or more."),
                    "Films": st.column_config.NumberColumn("Real films (2010-18)", format="%d"),
                },
            )
            my_slate = edited["Films planned"].fillna(0).clip(0, PLANNER_MAX_PER_TYPE).astype(int).to_numpy()
            customized = not np.array_equal(my_slate, recs[plan_risk])

            if my_slate.sum() == 0:
                st.warning("Add at least one film to the slate.")
            else:
                my_returns = slate_returns(my_slate, type_costs, type_draws, plan_budget)[:, 0]
                mine, rec = slate_summary(my_returns, plan_breakeven), rec_stats[plan_risk]
                spent = float(my_slate @ type_costs)
                if spent > plan_budget:
                    st.warning(f"This slate costs {fmt_money(spent)}, which is "   # \$ so $ isn't read as math
                               f"{fmt_money(spent - plan_budget)} over budget.".replace("$", "\\$"))

                # Returns are measured on the budget (or on the spend, if the slate goes over budget).
                base = max(plan_budget, spent)
                rec_base = max(plan_budget, float(recs[plan_risk] @ type_costs))

                def vs_rec(key, pct=False):   # change from the recommended slate, shown only once edited
                    d = mine[key] * base - rec[key] * rec_base if not pct else mine[key] - rec[key]
                    if not customized or abs(d) < (1e-9 if pct else 5e5):
                        return None
                    return f"{d * 100:+.1f} pts vs. recommended" if pct else f"{signed_money(d)} vs. recommended"

                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("Spent", fmt_money(spent), f"{int(my_slate.sum())} films", delta_color="off")
                m2.metric("Typical year", fmt_money(mine["typical_year"] * base), vs_rec("typical_year"),
                          help=f"Box office gross plus any unspent money in the median simulated year: "
                               f"{mine['typical_year']:.2f}x the budget.")
                m3.metric("Bad year", fmt_money(mine["bad_year"] * base), vs_rec("bad_year"),
                          help=f"1 in 10 simulated years brings back less than this "
                               f"({mine['bad_year']:.2f}x the budget).")
                m4.metric("Good year", fmt_money(mine["good_year"] * base), vs_rec("good_year"),
                          help=f"1 in 10 simulated years brings back more than this "
                               f"({mine['good_year']:.2f}x the budget).")
                m5.metric("Chance of losing money", f"{mine['lose_money']:.0%}", vs_rec("lose_money", pct=True),
                          delta_color="inverse",
                          help=f"Share of simulated years that bring back less than {plan_breakeven:g}x the budget.")
                margin = (mine["typical_year"] - plan_breakeven) * base
                st.caption(
                    (f"In a typical year this slate brings back {mine['typical_year']:.2f}x its budget: "
                     f"{fmt_money(abs(margin))} {'above' if margin >= 0 else 'below'} the break-even point of "
                     f"{fmt_money(plan_breakeven * base)} ({plan_breakeven:g}x).").replace("$", "\\$"))

                st.plotly_chart(slate_figure(my_returns, plan_breakeven,
                                             rec_returns[plan_risk] if customized else None), width="stretch")

            st.markdown("**The three risk levels side by side**")
            st.dataframe(
                pd.DataFrame([{"Risk level": risk, "Slate": slate_text(s), "Films": int(s.sum()),
                               "Spent": float(s @ type_costs) / 1e6,
                               "Typical year back": rec_stats[risk]["typical_year"]
                               * max(plan_budget, float(s @ type_costs)) / 1e6,
                               "Typical year": rec_stats[risk]["typical_year"],
                               "Bad year": rec_stats[risk]["bad_year"],
                               "Good year": rec_stats[risk]["good_year"],
                               "Chance of losing money": rec_stats[risk]["lose_money"] * 100}
                              for risk, s in recs.items()]),
                hide_index=True, width="stretch",
                column_config={
                    "Spent": st.column_config.NumberColumn(format="$%.0fM"),
                    "Typical year back": st.column_config.NumberColumn(format="$%.0fM"),
                    **{c: st.column_config.NumberColumn(format="%.2fx")
                       for c in ["Typical year", "Bad year", "Good year"]},
                    "Chance of losing money": st.column_config.NumberColumn(format="%.0f%%"),
                },
            )
            st.caption(
                f"How it works: each film type's outcomes come from the real {YEAR_MIN}–{YEAR_MAX} films that "
                f"fit it (a film can fit more than one type). The app simulates the year {PLANNER_SIMS:,} "
                "times, each time drawing every planned film's gross / budget from those real films and "
                "applying one real year's industry-wide swing to all of them. Limits: our nine years had no "
                "truly bad year for the industry (the worst was 18% below normal), so even with swings on, a "
                "big slate may look safer than it is; and the films in our data are ones with a reported box "
                "office, so quiet flops are under-counted. Most film types busted more often in "
                f"{RECENT_MIN}–{RECENT_MAX} than in {YEAR_MIN}–{YEAR_MAX} (see the bust rate columns), so "
                "today's odds are likely worse than these simulated years."
            )

# ======================= Budget distribution =======================
with tab_curve:
    st.subheader("Budget distribution by genre")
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
    st.divider()
    st.subheader("Budget stats")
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
    st.subheader("Risk vs. reward")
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
    st.divider()
    st.subheader("Blockbuster vs. bust")
    subset, biggest, worst = genre_extremes(data, genre_choice)
    if subset.empty:
        st.warning(f"No {genre_choice} films with reported box office in {years[0]}–{years[1]}.")
    else:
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
            f"{abs(worst['roi']) * 100:.0f}% of that. Same genre, opposite outcomes.".replace("$", "\\$")
        )
 
with tab_risk_stats:
    st.divider()
    st.subheader("ROI stats")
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
 
# ===================== Low-budget breakouts =====================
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
        m4.metric("Lost money", f"{s['lost_money']:.0%}",
                  help=f"Share that grossed less than {BREAKEVEN_MULTIPLE:g}x their budget (the break-even "
                       "point once marketing and the theaters' cut are counted).")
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
 
# ===================== Release-month seasonality =====================
with tab_release_month:
    st.divider()
    st.subheader("When should you release it?")
    st.caption("When in the year do movies do best, and does each genre have its own best season? "
               "Pick a genre to see how its films performed by release month.")
 
    r1, r2 = st.columns(2)
    season_genre = r1.selectbox("Genre", [ALL_GENRES] + GENRES, key="season_genre",
                                help="A film counts toward every genre it is tagged with.")
    measure = r2.radio("Measure", list(SEASON_MEASURES), horizontal=True,
                       help="Typical return = median worldwide gross / budget. "
                            f"Hit rate = share of films that broke even (grossed {BREAKEVEN_MULTIPLE:g}x their "
                            "budget or more, to cover marketing and the theaters' cut).")
 
    films = season_films(data, season_genre)
    if films.empty:
        st.warning(f"No {season_genre} films with reported box office in {years[0]}–{years[1]}.")
    else:
        months = season_table(films)
        col = SEASON_MEASURES[measure]
        baseline = (films["multiple"].median() if col == "median_multiple"
                    else (films["multiple"] >= BREAKEVEN_MULTIPLE).mean())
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
 
# ===================== Number of genres =====================
with tab_genre_count:
    st.divider()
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
            st.caption("Not enough films with both 1–2 and 4+ genres to compare them reliably.")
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
 
# ===================== ROI relationships =====================
with tab_roi:
    st.divider()
    st.subheader("How movie characteristics relate to ROI")
    st.write(
        "Explore how different movie characteristics relate to ROI. "
        "Movies are divided into four approximately equal groups: "
        "Low, Medium, High, and Very High."
    )

    selected_name = st.selectbox(
        "Choose a movie characteristic",
        list(ROI_VARIABLES.keys()),
        key="roi_relationship_variable",
    )
    selected_variable = ROI_VARIABLES[selected_name]

    roi_statistic = st.radio(
        "Choose ROI summary statistic",
        ["Median ROI", "Mean ROI"],
        horizontal=True,
        key="roi_statistic_choice",
    )

    if len(prepare_roi_data(data)) < 8:
        st.warning(f"Not enough films with reported box office in {years[0]}–{years[1]} to compare groups.")
    else:
        fig, correlation, summary, movie_count = roi_relationship_figure(
            data, selected_variable, selected_name, roi_statistic,
        )
        st.plotly_chart(fig, width="stretch")

        col1, col2 = st.columns(2)
        col1.metric("Pearson correlation (r)", f"{correlation:.3f}")
        col2.metric("Movies analyzed", f"{movie_count:,}")

        comparison = roi_comparison_metrics(summary, roi_statistic)
        strongest_name, strongest_r = strongest_roi_relationship(data)

        st.subheader("Quick analysis")
        col3, col4, col5 = st.columns(3)
        col3.metric(
            "Strongest ROI relationship", strongest_name, f"r = {strongest_r:.3f}", delta_color="off",
            help="Leaves out domestic, foreign and worldwide gross: ROI is calculated from gross, "
                 "so those are always related to it.",
        )
        col4.metric(
            f"Highest {roi_statistic} group", comparison["highest_group"],
            f"{comparison['highest_roi']:.2f} ROI", delta_color="off",
        )
        col5.metric("Low → Very High ROI change", f"{comparison['roi_change']:+.2f}")

        st.subheader("Key insight")
        st.info(roi_key_insight(summary, correlation, selected_name, roi_statistic))

        st.subheader(f"{selected_name} group ranges")
        st.write(
            "The ranges below show what Low, Medium, High, "
            "and Very High represent for the selected characteristic."
        )
        st.dataframe(create_range_table(summary, selected_name), width="stretch", hide_index=True)

        st.caption(
            "Each level contains approximately 25% of the movies. "
            "Hover over the graph to see the value range, median ROI, "
            "mean ROI, and number of movies in each group."
        )
        st.caption(
            "Uses the films that match the sidebar year range and have reported box office. "
            "The Pearson correlation measures only a straight-line relationship."
        )
