"""Read-only dashboard for saved NeuroMarket experiments."""
import hashlib
import io
import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

from neuromarket.visualization.charts import TEAL, deck_curves, interval, lines, reliability, style


st.set_page_config(page_title="NeuroMarket Research", layout="wide")
root = Path(__file__).resolve().parents[1]
run = Path(os.environ.get("NEUROMARKET_RUN", root / "results/primary"))
manifest = run / "run.json"
st.html("""
<style>
.stMainBlockContainer { max-width: 1200px; padding-top: 2.7rem; }
h1 { font-family: 'Spectral', 'Georgia', serif; font-weight: 650; font-size: clamp(2.4rem, 6vw, 4.2rem); }
.st-key-study { border-left: 4px solid #075E57; padding: 0.5rem 0 0.5rem 1.15rem; }
[data-testid="stMetricLabel"] { color: #375452; }
[data-testid="stMetricValue"] { font-variant-numeric: tabular-nums; }
</style>
""")
st.title("NeuroMarket", anchor=False)
if not manifest.exists():
    st.info("Generate the empirical results with `neuromarket experiment` or set NEUROMARKET_RUN to a saved run.")
    st.stop()

meta = json.loads(manifest.read_text())
if meta["result_kind"] != "empirical":
    st.error("Choose a saved empirical run.")
    st.stop()


@st.cache_data(show_spinner=False)
def load_table(path, checksum):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError("Saved table checksum differs from the run manifest.")
    return pd.read_csv(io.BytesIO(data))


def table(name):
    filename = f"{name}.csv"
    try:
        return load_table(run / filename, artifact_hashes[filename])
    except (OSError, KeyError, ValueError):
        st.error(f"Could not verify {filename}. Open a complete saved run and reload.")
        st.stop()


artifact_hashes = meta["artifacts"] | meta.get("publication_artifacts", {})

audit = meta["dataset_audit"]
config = meta["config"]
length = config["primary_trials"]
summary = table("model_summary")
pairs = table("paired_comparisons")
main = pairs.loc[pairs["primary"]].iloc[0]
with st.container(key="study"):
    st.markdown("Can adaptive memory predict the next deck choice in the Iowa Gambling Task?")
    st.caption(f"Mendeley Data v2 · Trials 1–{length} · {len(config['split_seeds'])} repeated participant-held-out evaluations")

cols = st.columns(3)
cols[0].metric("Participants", audit["participants_included"])
cols[1].metric("Trials in primary analysis", f"{audit['participants_included'] * length:,}")
cols[2].metric("AMVL − selected baseline NLL", f"{main['delta_nll']:+.4f}")
st.caption(f"95% paired participant interval [{main['low']:+.4f}, {main['high']:+.4f}] nats per choice. "
           "Negative differences favor AMVL.")

pages = ["Model comparison", "Behavior", "Choice predictions", "Parameters and robustness"]
page = st.segmented_control("Research view", pages, default=pages[0], selection_mode="single",
                            label_visibility="collapsed") or pages[0]

if page == pages[0]:
    st.header("Held-out predictive performance", anchor=False)
    setting_label = st.radio("Evaluation setting", ["Population", "Prefix calibration"], horizontal=True)
    setting = "population" if setting_label == "Population" else "calibration"
    view = summary.loc[summary["setting"].eq(setting)]
    if setting == "calibration":
        st.caption(f"Trials 1–{config['calibration_trials']} estimate individual loss weight and perseveration. "
                   f"Scores use trials {config['calibration_trials'] + 1}–{length}.")
    metric = st.selectbox("Score", ["nll", "accuracy", "brier"],
                          format_func={"nll": "Sequential negative log-likelihood",
                                       "accuracy": "Choice accuracy", "brier": "Multiclass Brier score"}.get)
    unit = {"nll": "NLL (nats per choice)", "accuracy": "Accuracy", "brier": "Brier score"}[metric]
    st.altair_chart(interval(view, row="model", point=metric, low=f"{metric}_low",
                             high=f"{metric}_high", axis=f"{unit} with 95% participant interval"), width="stretch")
    with st.expander("Score table"):
        st.dataframe(view.drop(columns="setting"), hide_index=True)
    contrast = pairs.loc[pairs["setting"].eq(setting)]
    st.subheader("Ablations and paired comparisons" if setting == "population" else "Paired calibration comparison",
                 anchor=False)
    st.altair_chart(interval(contrast, row="reference", point="delta_nll", low="low", high="high",
                             axis="Candidate − reference NLL (nats per choice)", zero=True), width="stretch")
    with st.expander("Paired estimates and exploratory tests"):
        st.dataframe(contrast.drop(columns="setting"), hide_index=True)
    if (run / "participant_metrics.csv").is_file():
        st.subheader("Participant variability", anchor=False)
        person = table("participant_metrics")
        model = st.selectbox("Participant score model", view["model"].tolist(), key="person_model")
        person = person.loc[person["setting"].eq(setting) & person["model"].eq(model)]
        points = alt.Chart(person).mark_circle(color=TEAL, size=65, opacity=0.7).encode(
            x=alt.X(f"{metric}:Q", title=unit, scale=alt.Scale(zero=False)),
            y=alt.Y("participant:N", title="Participant", sort=alt.SortField(field=metric), axis=None),
            tooltip=["participant:N", alt.Tooltip(f"{metric}:Q", format=".4f")],
        )
        st.altair_chart(style(points.properties(height=325)), width="stretch")

elif page == pages[1]:
    st.header("Behavior across trial blocks", anchor=False)
    st.caption("The task paused after trial 100. Blocks after the break contribute to this descriptive view.")
    observed = table("observed_choices").assign(source="Observed")
    st.altair_chart(deck_curves(observed), width="stretch")
    if (run / "behavior_blocks.csv").is_file():
        behavior = table("behavior_blocks")
        group = behavior.groupby(["session", "block"], as_index=False)[["balance", "advantageous", "mean_net"]].mean()
    else:
        group = table("behavior_summary")
    group["session"] = group["session"].map({1: "Before break", 2: "After break"})
    score = st.selectbox("Behavior measure", ["balance", "advantageous", "mean_net"],
                         format_func={"balance": "Mean end-of-block credits", "advantageous": "Deck C/D choice share",
                                      "mean_net": "Mean net credits per choice"}.get)
    axis = {"balance": "End-of-block credits", "advantageous": "C/D choice share", "mean_net": "Net credits"}[score]
    st.altair_chart(lines(group, "block", score, "session", "Block of 20 trials", axis), width="stretch")
    st.subheader("Dataset quality", anchor=False)
    st.caption(f"{audit['verified_files']} files verified by publisher checksum. "
               f"{audit['trials_included']:,} trials across both task segments. "
               f"{len(audit['exclusions'])} participant sequences excluded.")
    st.dataframe(pd.Series(audit["missing_by_source_column"], name="Missing cells")
                 .rename_axis("Publisher column").reset_index(), hide_index=True)
    if audit["exclusions"]:
        st.dataframe(audit["exclusions"], hide_index=True)
    st.markdown("[Mendeley dataset and CC BY 4.0 terms](https://data.mendeley.com/datasets/2pw2m39yct/2)")

elif page == pages[2]:
    st.header("Observed choices and held-out predictions", anchor=False)
    model_list = summary.loc[summary["setting"].eq("population"), "model"].tolist()
    model = st.selectbox("Model", model_list, index=model_list.index("AMVL"))
    expected = table("expected_choices").query("model == @model").melt(
        id_vars=["block"], value_vars=["p_A", "p_B", "p_C", "p_D"], var_name="deck", value_name="share")
    expected["deck"] = expected["deck"].str[-1]
    observed = table("observed_choices").query("session == 1 and block <= @length / 20")
    st.altair_chart(deck_curves(pd.concat([observed.assign(source="Observed"),
                                         expected.assign(source="Expected")], ignore_index=True)), width="stretch")
    left, right = st.columns(2)
    with left:
        st.subheader("One-step learning curves", anchor=False)
        curves = table("learning_curves").query("setting == 'population'")
        curves = curves.loc[curves["model"].isin(["Selected established", model])].copy()
        curves["Smoothed NLL"] = curves.groupby("model")["nll"].transform(
            lambda scores: scores.rolling(10, min_periods=1).mean())
        st.altair_chart(lines(curves, "trial", "Smoothed NLL", "model", "Trial", "NLL, trailing 10-trial mean"),
                        width="stretch")
        with st.expander("Performance by block"):
            st.dataframe(table("block_metrics").query("setting == 'population' and model == @model")
                         [["block", "nll", "accuracy", "brier"]], hide_index=True)
    with right:
        st.subheader("Classwise reliability", anchor=False)
        deck = st.selectbox("Calibration deck", list("ABCD"))
        bins = table("calibration").query("setting == 'population' and model == @model and deck == @deck")
        st.altair_chart(reliability(bins, deck), width="stretch")

else:
    st.header("Parameter estimates and diagnostics", anchor=False)
    panel = st.radio("Diagnostic", ["Empirical estimates", "Forward simulations", "Synthetic recovery"], horizontal=True)
    if panel == "Empirical estimates":
        fits = ["Population folds"]
        if (run / "parameters.csv").is_file():
            params = table("parameters")
            fits.append("Held-out participant prefixes")
        else:
            params = table("population_parameters")
        view = st.selectbox("Fit", fits)
        stage = "outer" if view == "Population folds" else "prefix"
        params = params.loc[params["stage"].eq(stage)]
        if stage == "prefix":
            params = params.loc[params["parameter"].isin(["loss_weight", "perseveration"])]
        else:
            st.caption("Repeated fold estimates use overlapping training groups.")
        model_options = sorted(params["model"].unique())
        model = st.selectbox("Model", model_options, index=model_options.index("AMVL"))
        params = params.loc[params["model"].eq(model)]
        param = st.selectbox("Parameter", sorted(params["parameter"].unique()))
        params = params.loc[params["parameter"].eq(param)]
        chart = alt.Chart(params).mark_bar(color=TEAL).encode(
            x=alt.X("estimate:Q", bin=alt.Bin(maxbins=25), title="Parameter estimate"),
            y=alt.Y("count()", title="Estimates"))
        st.altair_chart(style(chart.properties(height=230)), width="stretch")
        st.dataframe(params, hide_index=True)
        with st.expander("Optimizer initialization sensitivity"):
            starts = table("optimizer_starts").query("stage == 'outer' and model == @model")
            st.dataframe(starts, hide_index=True)
    elif panel == "Forward simulations":
        st.caption("Simulated choice sequences compared with held-out observations. Bands describe replicated cohorts.")
        checks = table("forward_checks")
        fold = st.selectbox("Outer fold", sorted(checks["fold"].unique()))
        stat = st.selectbox("Statistic", ["Repeat share", "C/D share", *list("ABCD")])
        checks = checks.query("fold == @fold and statistic == @stat")
        base = alt.Chart(checks)
        x = alt.X("block:Q", title="Block of 20 trials", axis=alt.Axis(tickMinStep=1))
        band = base.mark_area(opacity=0.2).encode(x=x, y=alt.Y("low:Q", title=stat), y2="high:Q", color="model:N")
        mid = base.mark_line(point=True).encode(x=x, y="median:Q", color="model:N")
        data = base.mark_line(color="#142E31", strokeDash=[5, 4]).encode(x=x, y="observed:Q")
        st.altair_chart(style((band + mid + data).properties(height=285)), width="stretch")
        st.caption("The dashed line shows the observed fold mean.")
        st.dataframe(checks.drop(columns=["statistic", "fold"]), hide_index=True)
    else:
        st.caption("Synthetic agents with known parameters provide a recovery check.")
        estimates = table("synthetic_recovery_agents")
        param = st.selectbox("Generating parameter", sorted(estimates["parameter"].unique()))
        estimates = estimates.loc[estimates["parameter"].eq(param)]
        points = alt.Chart(estimates).mark_circle(color=TEAL, size=65).encode(
            x=alt.X("true:Q", title="Generating value"), y=alt.Y("estimate:Q", title="Recovered value"),
            tooltip=["seed:O", "agent:O", "true:Q", "estimate:Q", "boundary:N"],
        )
        boundary = float(estimates[["true", "estimate"]].max().max())
        line = alt.Chart(pd.DataFrame({"true": [0, boundary], "estimate": [0, boundary]})).mark_line(
            color="#69817C", strokeDash=[4, 4]).encode(x="true:Q", y="estimate:Q")
        st.altair_chart(style((line + points).properties(height=290)), width="stretch")
        st.dataframe(table("synthetic_recovery_summary"), hide_index=True)
