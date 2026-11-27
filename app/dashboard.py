"""Streamlit view over the outbreak store.

    streamlit run app/dashboard.py

Two design rules govern every chart here, and both come from how outbreak
dashboards actually mislead people.

First, the incomplete window is drawn differently from the complete one. The
epidemic curve always falls away at the right-hand edge because recent cases
have not been reported yet, and a dashboard that renders that fall in the same
ink as real data invites the reader to call a decline that has not happened.

Second, no dual axes and no chart that puts two different scales on one frame.
Rt and case counts get separate charts sharing an x axis.
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.epi import case_fatality_ratio, epidemic_curve, estimate_rt  # noqa: E402
from src.nowcast import fit_delay_distribution, incomplete_days, nowcast  # noqa: E402
from src.spatial import summarise_zones  # noqa: E402
from src.store import Store  # noqa: E402

# Validated categorical slots 1 and 2. See references in the repository README.
OBSERVED = "#2a78d6"
INCOMPLETE = "#eb6834"
INK = "#14171a"
MUTED = "#5b6169"
GRID = "#e3dfd6"

st.set_page_config(page_title="Epidemic intelligence", layout="wide")


@st.cache_resource
def get_store() -> Store:
    return Store("data/outbreak.db")


def recessive_axes(chart: alt.Chart) -> alt.Chart:
    return chart.configure_axis(
        grid=True,
        gridColor=GRID,
        gridOpacity=0.7,
        domainColor=GRID,
        tickColor=GRID,
        labelColor=MUTED,
        titleColor=MUTED,
        labelFontSize=11,
        titleFontSize=11,
    ).configure_view(strokeWidth=0).configure_legend(
        labelColor=MUTED, titleColor=MUTED, labelFontSize=11, titleFontSize=11
    )


store = get_store()
latest = store.latest_report_date()

if latest is None:
    st.title("Epidemic intelligence")
    st.error("No cases in the store. Run `python scripts/generate_outbreak.py` first.")
    st.stop()

st.title("Epidemic intelligence")
st.caption(
    "Synthetic outbreak data. Parameterised on published Bundibugyo ebolavirus "
    "characteristics; no real case, person or place appears anywhere in this project."
)

# --- controls -------------------------------------------------------------
zones_all = store.zones()
first_report = min(c.report_date for c in store.cases())

controls = st.columns([2, 1, 1])
as_of: date = controls[0].slider(
    "Reconstruct the picture as of",
    min_value=first_report + timedelta(days=21),
    max_value=latest,
    value=latest,
    help="Filters on report date, so this is what the response could actually see that day.",
)
zone_choice = controls[1].selectbox(
    "Health zone", ["All zones"] + [z.name for z in zones_all]
)
window = controls[2].slider("Rt window (days)", 3, 21, 7)

all_cases = store.cases(as_of=as_of)
cases = all_cases if zone_choice == "All zones" else store.cases(zone=zone_choice, as_of=as_of)

if not cases:
    st.warning("No cases match this selection.")
    st.stop()

delays = fit_delay_distribution(all_cases)
axis, observed = epidemic_curve(cases)
nc = nowcast(axis, observed, delays, as_of=as_of)
incomplete = set(incomplete_days(axis, delays, as_of=as_of))
cfr = case_fatality_ratio(cases)

# --- headline figures -----------------------------------------------------
tiles = st.columns(5)
tiles[0].metric("Cases reported", f"{len(cases):,}")
tiles[1].metric("Deaths", f"{cfr.deaths:,}")
tiles[2].metric(
    "CFR, resolved outcomes",
    f"{cfr.resolved:.1%}",
    delta=f"{cfr.resolved - cfr.naive:+.1%} vs naive",
    delta_color="off",
    help="Deaths over deaths plus recoveries. The naive ratio understates while "
    "outcomes are pending.",
)
tiles[3].metric("Median onset to report", f"{delays.median_days} d")
tiles[4].metric(
    "Est. cases not yet reported",
    f"{nc.unreported_estimate:.0f}",
    help="Onset has occurred, the case is not yet in the line list.",
)

# --- epidemic curve -------------------------------------------------------
st.subheader("Epidemic curve by onset date")

curve = pd.DataFrame(
    {
        "date": axis,
        "observed": nc.observed,
        "estimate": nc.estimate,
        "lower": nc.lower,
        "upper": nc.upper,
        "reported": [delays.coverage((as_of - d).days) for d in axis],
        "status": ["Complete" if d not in incomplete else "Incomplete" for d in axis],
    }
)

bars = (
    alt.Chart(curve)
    .mark_bar(size=4, cornerRadiusTopLeft=2, cornerRadiusTopRight=2)
    .encode(
        x=alt.X("date:T", title=None),
        y=alt.Y("observed:Q", title="Cases by onset date"),
        color=alt.Color(
            "status:N",
            title=None,
            scale=alt.Scale(
                domain=["Complete", "Incomplete"], range=[OBSERVED, INCOMPLETE]
            ),
            legend=alt.Legend(orient="top-left", direction="horizontal"),
        ),
        tooltip=[
            alt.Tooltip("date:T", title="Onset"),
            alt.Tooltip("observed:Q", title="Reported so far"),
            alt.Tooltip("reported:Q", title="Fraction reported", format=".0%"),
            alt.Tooltip("estimate:Q", title="Nowcast estimate", format=".1f"),
            alt.Tooltip("lower:Q", title="95% lower", format=".1f"),
            alt.Tooltip("upper:Q", title="95% upper", format=".1f"),
        ],
    )
)

band = (
    alt.Chart(curve[curve["status"] == "Incomplete"])
    .mark_area(opacity=0.18, color=INCOMPLETE)
    .encode(x="date:T", y="lower:Q", y2="upper:Q")
)

points = (
    alt.Chart(curve[curve["status"] == "Incomplete"])
    .mark_point(size=26, filled=True, color=INCOMPLETE)
    .encode(x="date:T", y="estimate:Q")
)

st.altair_chart(
    recessive_axes(
        alt.layer(band, bars, points)
        .resolve_scale(y="shared")
        .properties(height=280)
    ),
    use_container_width=True,
)

if incomplete:
    st.caption(
        f"The last {len(incomplete)} days are shaded because reporting is incomplete. "
        f"The dots and band are the nowcast estimate with a 95 percent interval. "
        f"Any apparent decline inside that window is a reporting artefact until "
        f"reporting catches up. Days where under "
        f"{nc.coverage_floor:.0%} has been reported are left unadjusted, because "
        f"the multiplier would be too large to publish honestly."
    )

# --- Rt -------------------------------------------------------------------
st.subheader("Effective reproduction number")

rt = estimate_rt(axis, observed, window_days=window)
if len(rt.mean) == 0:
    st.info("Too few days of data to estimate Rt for this selection.")
else:
    rt_df = pd.DataFrame(
        {"date": rt.dates, "mean": rt.mean, "lower": rt.lower, "upper": rt.upper}
    )
    rt_band = (
        alt.Chart(rt_df)
        .mark_area(opacity=0.16, color=OBSERVED)
        .encode(x=alt.X("date:T", title=None), y="lower:Q", y2="upper:Q")
    )
    rt_line = (
        alt.Chart(rt_df)
        .mark_line(strokeWidth=2, color=OBSERVED)
        .encode(
            x="date:T",
            y=alt.Y("mean:Q", title=f"Rt ({window}-day window)"),
            tooltip=[
                alt.Tooltip("date:T", title="Date"),
                alt.Tooltip("mean:Q", title="Rt", format=".2f"),
                alt.Tooltip("lower:Q", title="95% lower", format=".2f"),
                alt.Tooltip("upper:Q", title="95% upper", format=".2f"),
            ],
        )
    )
    threshold = (
        alt.Chart(pd.DataFrame({"y": [1.0]}))
        .mark_rule(strokeDash=[4, 4], color=MUTED, strokeWidth=1)
        .encode(y="y:Q")
    )
    st.altair_chart(
        recessive_axes((rt_band + rt_line + threshold).properties(height=240)),
        use_container_width=True,
    )
    st.caption(
        "Cori method, gamma prior shape 1 scale 5, Ebola serial interval "
        "(mean 15.3 days, SD 9.3). Windows overlapping the reporting-delay tail "
        "are omitted rather than estimated, because reporting lag biases Rt "
        "downwards exactly when a response most wants to believe it. Small case "
        "counts pull the estimate towards the prior mean of 5, so read the band."
    )

# --- zones ----------------------------------------------------------------
st.subheader("Health zones")
summaries = summarise_zones(all_cases, zones_all, as_of=as_of)
zone_df = pd.DataFrame(
    [
        {
            "Zone": s.zone,
            "Status": "Active" if s.is_active else "No case in 21 days",
            "Cases": s.cases,
            "Last 21 days": s.cases_last_21_days,
            "Deaths": s.deaths,
            "Attack rate /100k": round(s.attack_rate_per_100k, 1),
            "CFR": f"{s.naive_cfr:.1%}",
            "Treatment centre": "Yes" if s.has_treatment_centre else "No",
            "Median km to centre": (
                round(s.median_km_to_treatment, 1)
                if s.median_km_to_treatment is not None
                else None
            ),
        }
        for s in summaries
    ]
)
st.dataframe(zone_df, hide_index=True, use_container_width=True)
st.caption(
    "Active means at least one case with onset in the last 21 days. Distance to "
    "the nearest treatment centre is included because it predicts both survival "
    "and onward household transmission: a case that stays home for four days "
    "infects the household."
)
