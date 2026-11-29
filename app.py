"""
Streamlit monitoring dashboard for the Telco churn model.

Run from the repository root:
    streamlit run app.py

The dashboard reads logs/batch_summary.csv and logs/prediction_log.csv on
every rerun, so new batches show up without restarting the app. The sidebar
buttons log the next scheduled batch (for the live demo), log the rest, or
clear the logs. All scoring logic lives in churn_monitoring.py.
"""

from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import churn_monitoring as cm

st.set_page_config(page_title="Churn Model Monitor", layout="wide")

# Categorical slots validated with the dataviz palette checker (light mode).
TYPE_COLORS = {"normal": "#257de0", "input_drift": "#f47230", "concept_drift": "#00b894"}
TYPE_LABELS = {"normal": "Normal", "input_drift": "Input drift", "concept_drift": "Concept drift"}
METRIC_COLORS = {"Batch recall": "#257de0", "Batch F1": "#f47230", "Rolling recall": "#191919"}
ALERT_RED = "#d0342c"
REFERENCE_GRAY = "#666666"


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Building the simulated stream...")
def stream_batches():
    return cm.build_stream()


@st.cache_data(show_spinner=False)
def reference_stats(trained_at: str) -> dict:
    return cm.load_reference()


if not cm.MONITORED_MODEL.exists() or not cm.REFERENCE_FILE.exists():
    with st.spinner("No trained model found. Training now (about a minute)..."):
        cm.train(verbose=False)

reference = reference_stats(cm.json.loads(cm.REFERENCE_FILE.read_text())["trained_at"])
predictions, summary = cm.read_logs()
original = summary[summary["model_version"] == "original"].reset_index(drop=True) \
    if not summary.empty else summary

# ---------------------------------------------------------------------------
# Sidebar: stream controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Simulated stream")
    upcoming = cm.next_batch_name()
    done = len(original)
    st.progress(done / len(cm.SCHEDULE), text=f"{done} of {len(cm.SCHEDULE)} weekly batches logged")

    if upcoming:
        step = next(s for s in cm.SCHEDULE if s["batch"] == upcoming)
        st.caption(f"Next: **{upcoming.replace('_', ' ').title()}** ({TYPE_LABELS[step['type']].lower()})")
    else:
        st.caption("All scheduled batches have been logged.")

    if st.button("Log next batch", type="primary", disabled=upcoming is None, use_container_width=True):
        with st.spinner(f"Scoring {upcoming}..."):
            cm.log_next_batch(stream_batches())
        st.rerun()
    if st.button("Log all remaining batches", disabled=upcoming is None, use_container_width=True):
        with st.spinner("Scoring the remaining batches..."):
            batches = stream_batches()
            while cm.log_next_batch(batches) is not None:
                pass
        st.rerun()
    if st.button("Reset logs", use_container_width=True):
        cm.reset_logs()
        st.rerun()
    if st.button("Refresh from disk", use_container_width=True):
        st.rerun()

    st.divider()
    st.subheader("Monitored model")
    st.markdown(
        f"{reference['monitored_model']}  \n"
        + ", ".join(f"`{k}={v}`" for k, v in reference["best_params"].items())
    )
    st.markdown(
        f"Test recall **{reference['test_recall']:.3f}** · test F1 **{reference['test_f1']:.3f}**  \n"
        f"Retraining threshold: rolling recall below **{reference['retrain_recall_threshold']:.3f}**"
    )
    st.divider()
    st.subheader("Alert rules")
    st.markdown(
        f"- **Input drift:** PSI > {cm.PSI_ALERT} on monthly charges or tenure, or month-to-month "
        f"share more than {cm.SHARE_SHIFT_ALERT:.0%} points from training\n"
        f"- **Prediction drift:** predicted churn rate more than {cm.PRED_RATE_SHIFT_ALERT:.0%} points "
        f"from reference, or probability PSI > {cm.PSI_ALERT}\n"
        f"- **Retrain:** {cm.ROLLING_WINDOW}-batch pooled recall more than "
        f"{cm.RETRAIN_RECALL_DROP:.0%} points below test recall"
    )

# ---------------------------------------------------------------------------
# Header and status
# ---------------------------------------------------------------------------
st.title("Customer Churn Model Monitor")
st.caption(
    "Telco Customer Churn · simulated weekly batches from the held-out 20% · "
    "drift batches are synthetic (see README)"
)

if original.empty:
    st.info("No batches logged yet. Use **Log next batch** in the sidebar to start the stream.")
    st.stop()

latest = original.iloc[-1]


def status_card(column, title: str, flagged: bool, detail: str) -> None:
    icon, label = ("⚠️", "Alert") if flagged else ("✅", "OK")
    with column.container(border=True):
        st.markdown(f"**{title}**")
        st.markdown(f"{icon} **{label}**")
        st.caption(detail)


st.subheader(f"Latest batch: {latest['batch'].replace('_', ' ').title()} "
             f"({TYPE_LABELS[latest['batch_type']]}, week of {latest['week_of']})")
c1, c2, c3 = st.columns(3)
status_card(c1, "Input drift", latest["input_drift_flag"],
            f"PSI charges {latest['psi_monthly_charges']:.2f} · tenure {latest['psi_tenure']:.2f} · "
            f"month-to-month {latest['month_to_month_share']:.0%} "
            f"(training {reference['train_month_to_month_share']:.0%})")
status_card(c2, "Prediction drift", latest["prediction_drift_flag"],
            f"Predicted churn rate {latest['predicted_churn_rate']:.0%} "
            f"(reference {reference['reference_predicted_churn_rate']:.0%}) · "
            f"probability PSI {latest['psi_churn_probability']:.2f}")
status_card(c3, "Retraining", latest["retrain_flag"],
            f"Rolling recall {latest['rolling_recall']:.3f} vs threshold "
            f"{reference['retrain_recall_threshold']:.3f}")

previous = original.iloc[-2] if len(original) > 1 else None
k1, k2, k3, k4, k5 = st.columns(5)
for col, label, key, fmt in [  # rates are neutral (gray delta); scores go red when they fall
    (k1, "Recall", "recall", "{:.3f}"),
    (k2, "F1", "f1", "{:.3f}"),
    (k3, "Rolling recall", "rolling_recall", "{:.3f}"),
    (k4, "Predicted churn rate", "predicted_churn_rate", "{:.1%}"),
    (k5, "Actual churn rate", "actual_churn_rate", "{:.1%}"),
]:
    delta = None
    if previous is not None:
        diff = latest[key] - previous[key]
        delta = f"{diff * 100:+.1f} pts" if "rate" in key else f"{diff:+.3f}"
    col.metric(label, fmt.format(latest[key]), delta, delta_color="off" if "rate" in key else "normal")

# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
original["Week"] = original["batch"].str.replace("week_", "W", regex=False)
week_order = original["Week"].tolist()
original["Batch type"] = original["batch_type"].map(TYPE_LABELS)
x_week = alt.X("Week:N", sort=week_order, title=None, axis=alt.Axis(labelAngle=0))
type_scale = alt.Scale(domain=list(TYPE_LABELS.values()), range=list(TYPE_COLORS.values()))


def reference_rule(value: float, label: str, color: str = REFERENCE_GRAY, dash=(4, 4)):
    frame = pd.DataFrame({"y": [value], "label": [label]})
    rule = alt.Chart(frame).mark_rule(color=color, strokeDash=list(dash), strokeWidth=1.5).encode(y="y:Q")
    text = alt.Chart(frame).mark_text(align="right", dx=-4, dy=-7, color=color, fontSize=11).encode(
        x=alt.value("width"), y="y:Q", text="label:N")
    return rule + text


def type_band():
    """Light background band per batch type so the drift periods are visible."""
    return alt.Chart(original).mark_rect(opacity=0.07).encode(
        x=x_week, color=alt.Color("Batch type:N", scale=type_scale, legend=alt.Legend(orient="top", title=None)),
    )


tab_perf, tab_input, tab_pred, tab_retrain, tab_log = st.tabs(
    ["Performance", "Input drift", "Prediction drift", "Retraining", "Logs"]
)

with tab_perf:
    st.markdown("Recall and F1 need actual outcomes. In production those arrive late; "
                "the input and prediction tabs work without them.")
    long = original.melt(
        id_vars=["Week", "Batch type", "customers", "actual_churn_rate"],
        value_vars=["recall", "f1", "rolling_recall"], var_name="metric", value_name="score",
    )
    long["Metric"] = long["metric"].map({"recall": "Batch recall", "f1": "Batch F1",
                                         "rolling_recall": "Rolling recall"})
    hover = alt.selection_point(fields=["Week"], nearest=True, on="pointerover", empty=False)
    metric_scale = alt.Scale(domain=list(METRIC_COLORS), range=list(METRIC_COLORS.values()))
    lines = alt.Chart(long).mark_line(strokeWidth=2).encode(
        x=x_week, y=alt.Y("score:Q", title="Churn-class score", scale=alt.Scale(domain=[0.3, 1])),
        color=alt.Color("Metric:N", scale=metric_scale, legend=alt.Legend(orient="top", title=None)),
    )
    points = lines.mark_point(filled=True, size=70).encode(
        color=alt.Color("Metric:N", scale=metric_scale, legend=None),
        opacity=alt.condition(hover, alt.value(1), alt.value(0.6)),
        tooltip=["Week:N", "Batch type:N", "Metric:N", alt.Tooltip("score:Q", format=".3f"),
                 alt.Tooltip("customers:Q", title="Customers"),
                 alt.Tooltip("actual_churn_rate:Q", title="Actual churn rate", format=".1%")],
    ).add_params(hover)
    crosshair = alt.Chart(long).mark_rule(color="#bbbbbb").encode(x=x_week).transform_filter(hover)
    flags = alt.Chart(original[original["retrain_flag"]]).mark_point(
        shape="diamond", size=180, color=ALERT_RED, filled=False, strokeWidth=2
    ).encode(x=x_week, y="rolling_recall:Q", tooltip=[alt.Tooltip("Week:N"), alt.Tooltip(
        "rolling_recall:Q", title="Rolling recall (flagged)", format=".3f")])
    chart = (type_band() + lines + points + crosshair + flags
             + reference_rule(reference["retrain_recall_threshold"],
                              f"Retraining threshold {reference['retrain_recall_threshold']:.3f}",
                              color=ALERT_RED)).resolve_scale(color="independent").properties(height=360)
    st.altair_chart(chart, use_container_width=True)
    st.caption("Red diamonds mark batches where the retraining flag fired.")

    perf_table = original[["Week", "Batch type", "customers", "accuracy", "precision", "recall",
                           "f1", "roc_auc", "rolling_recall", "retrain_flag"]]
    st.dataframe(perf_table.style.format({c: "{:.3f}" for c in
                                          ["accuracy", "precision", "recall", "f1", "roc_auc", "rolling_recall"]}),
                 hide_index=True, use_container_width=True)

with tab_input:
    st.markdown("Customer characteristics compared with the training data. "
                "These signals are available as soon as a batch is scored.")
    panels = [
        ("mean_monthly_charges", reference["train_mean_monthly_charges"], "Mean monthly charges ($)", "$.2f"),
        ("month_to_month_share", reference["train_month_to_month_share"], "Month-to-month share", ".1%"),
        ("mean_tenure", reference["train_mean_tenure"], "Mean tenure (months)", ".1f"),
    ]
    cols = st.columns(3)
    for col, (field, ref_value, title, fmt) in zip(cols, panels):
        bars = alt.Chart(original).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=x_week,
            y=alt.Y(f"{field}:Q", title=None, axis=alt.Axis(format="%") if "%" in fmt else alt.Axis()),
            color=alt.Color("Batch type:N", scale=type_scale, legend=alt.Legend(orient="top", title=None)),
            tooltip=["Week:N", "Batch type:N", alt.Tooltip(f"{field}:Q", title=title, format=fmt)],
        )
        col.markdown(f"**{title}**")
        col.altair_chart((bars + reference_rule(ref_value, "training")).properties(height=260),
                         use_container_width=True)

    st.markdown("**Population stability index (PSI)** · under 0.1 stable, 0.1–0.2 moderate, "
                f"over {cm.PSI_ALERT} alert")
    psi_table = original[["Week", "Batch type", "customers_altered", "psi_monthly_charges",
                          "psi_tenure", "month_to_month_share", "input_drift_flag"]]
    st.dataframe(psi_table.style.format({"psi_monthly_charges": "{:.3f}", "psi_tenure": "{:.3f}",
                                         "month_to_month_share": "{:.1%}"}),
                 hide_index=True, use_container_width=True)

with tab_pred:
    left, right = st.columns([3, 2])
    with left:
        st.markdown("**Share of customers predicted to churn**")
        bars = alt.Chart(original).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=x_week, y=alt.Y("predicted_churn_rate:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("Batch type:N", scale=type_scale, legend=alt.Legend(orient="top", title=None)),
            tooltip=["Week:N", "Batch type:N",
                     alt.Tooltip("predicted_churn_rate:Q", title="Predicted churn rate", format=".1%"),
                     alt.Tooltip("actual_churn_rate:Q", title="Actual churn rate", format=".1%")],
        )
        rate = reference["reference_predicted_churn_rate"]
        band = alt.Chart(pd.DataFrame({"lo": [rate - cm.PRED_RATE_SHIFT_ALERT],
                                       "hi": [rate + cm.PRED_RATE_SHIFT_ALERT]})).mark_rect(
            color=REFERENCE_GRAY, opacity=0.08).encode(y="lo:Q", y2="hi:Q")
        st.altair_chart((band + bars + reference_rule(rate, f"reference {rate:.1%}")).properties(height=300),
                        use_container_width=True)
        st.caption("Gray band = no-alert zone (reference ± 10 points).")
    with right:
        st.markdown("**Churn probability distribution**")
        choice = st.selectbox("Batch", week_order, index=len(week_order) - 1, label_visibility="collapsed")
        batch_name = original.loc[original["Week"] == choice, "batch"].iloc[0]
        current = predictions[(predictions["batch"] == batch_name)
                              & (predictions["model_version"] == "original")]["churn_probability"]
        bins = np.linspace(0, 1, 11)
        hist = pd.DataFrame({
            "bin": [f"{a:.1f}–{b:.1f}" for a, b in zip(bins[:-1], bins[1:])] * 2,
            "share": np.r_[np.histogram(reference["reference_probability"], bins)[0] / len(reference["reference_probability"]),
                           np.histogram(current, bins)[0] / max(len(current), 1)],
            "Source": ["Reference"] * 10 + [choice] * 10,
        })
        dist = alt.Chart(hist).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("bin:N", title="Churn probability", axis=alt.Axis(labelAngle=-45)),
            xOffset="Source:N",
            y=alt.Y("share:Q", title=None, axis=alt.Axis(format="%")),
            color=alt.Color("Source:N", scale=alt.Scale(range=["#9c9c9c", "#257de0"]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=["Source:N", "bin:N", alt.Tooltip("share:Q", format=".1%")],
        ).properties(height=270)
        st.altair_chart(dist, use_container_width=True)
        st.caption(f"Probability PSI for {choice}: "
                   f"{original.loc[original['Week'] == choice, 'psi_churn_probability'].iloc[0]:.3f}")

with tab_retrain:
    retrained = summary[summary["model_version"] == "retrained"]
    if retrained.empty:
        st.info("The retraining comparison appears once week 12 is logged. After the flag fires, "
                "the model is refit on the training data plus the labeled concept-drift weeks "
                f"(weights {cm.RECENT_WEIGHT}× on the new rows), and week 12 is scored by both models.")
    else:
        before = summary[(summary["model_version"] == "original") & (summary["batch"] == retrained["batch"].iloc[0])]
        compare = pd.concat([before, retrained])[["model_version", "precision", "recall", "f1", "roc_auc",
                                                  "predicted_churn_rate"]]
        compare["model_version"] = compare["model_version"].map(
            {"original": "Original model", "retrained": f"Retrained (recent weight {cm.RECENT_WEIGHT})"})
        st.markdown(f"**{retrained['batch'].iloc[0].replace('_', ' ').title()}: original vs retrained model**")
        st.dataframe(compare.set_index("model_version").style.format(
            {"precision": "{:.3f}", "recall": "{:.3f}", "f1": "{:.3f}", "roc_auc": "{:.3f}",
             "predicted_churn_rate": "{:.1%}"}), use_container_width=True)
        r_old, r_new = before["recall"].iloc[0], retrained["recall"].iloc[0]
        st.markdown(f"Recall moves from **{r_old:.3f}** to **{r_new:.3f}**, "
                    f"{'back above' if r_new >= reference['retrain_recall_threshold'] else 'still below'} "
                    f"the {reference['retrain_recall_threshold']:.3f} threshold.")
        sensitivity = cm.RESULTS_DIR / "retraining_weight_sensitivity.csv"
        if sensitivity.exists():
            st.markdown("**Sensitivity to the recent-data weight** (week 12)")
            st.dataframe(pd.read_csv(sensitivity, index_col=0)[["Precision", "Recall", "F1", "ROC-AUC"]]
                         .style.format("{:.3f}"), use_container_width=True)

with tab_log:
    st.markdown("**Batch summary log** (`logs/batch_summary.csv`)")
    st.dataframe(summary, hide_index=True, use_container_width=True)
    st.markdown("**Prediction log** (`logs/prediction_log.csv`)")
    st.dataframe(predictions.tail(500), hide_index=True, use_container_width=True)
    st.download_button("Download prediction log", predictions.to_csv(index=False),
                       "prediction_log.csv", "text/csv")
