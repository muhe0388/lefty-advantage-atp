"""Lefty Lab: ATP pre-match predictor with a handedness switch.

Run from the repository root:  streamlit run app/app.py
Reads only small committed files:
  data/app/*.csv          (written by notebooks/02_features.ipynb)
  models/*.joblib, *.csv  (written by notebooks/03_model.ipynb)
  results/*.csv           (written by notebooks/04_analysis.ipynb)
"""
from html import escape
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent      # repository root
SURFACES = ["Hard", "Clay", "Grass"]
# court colour (inside lines), surround colour, accent used for charts
COURT = {"Hard": ("#2c63a8", "#3b7d55", "#2c63a8"), "Clay": ("#c45a2c", "#a94a22", "#c45a2c"), "Grass": ("#4f9a3f", "#3f8233", "#3f8a35")}
BALL = "#dff04a"
INK = "#13202a"

st.set_page_config(page_title="Lefty Lab · ATP Match Predictor", page_icon="🎾", layout="wide")


# ----------------------------------------------------------------- data
@st.cache_data
def load():
    ps = pd.read_csv(ROOT / "data/app/player_state.csv", parse_dates=["date"], index_col="id")
    m = pd.read_csv(ROOT / "data/app/h2h_matches.csv", parse_dates=["tourney_date"])
    serve = pd.read_csv(ROOT / "data/app/player_serve.csv", index_col=["id", "surface"])   # career serve totals
    results = {k: pd.read_csv(ROOT / f"results/{k}.csv") for k in
               ["raw_win_rates", "equal_strength_edge", "robustness", "serve_gaps", "familiarity"]}
    metrics = pd.read_csv(ROOT / "models/test_metrics.csv")
    return ps, m, serve, results, metrics


@st.cache_resource
def load_models():
    return joblib.load(ROOT / "models/win_prob_models.joblib")


ps, matches, serve, results, metrics = load()
bundle = load_models()
lr_base, BASE = bundle["models"]["logistic_Base"]
lr_hand, HAND = bundle["models"]["logistic_Base + Hand"]
RANK_FILL = bundle["rank_fill"]


# ----------------------------------------------------------------- model
def features(a, b, surface, bo5):
    """Same definitions as 02_features.ipynb, for a hypothetical match between a and b."""
    blend = lambda p: 0.5 * p.elo + 0.5 * p[f"elo_{surface}"]
    rate = lambda p: (p[f"wins_{surface}"] + 5) / (p[f"n_{surface}"] + 10)
    ra = a["rank"] if pd.notna(a["rank"]) else RANK_FILL
    rb = b["rank"] if pd.notna(b["rank"]) else RANK_FILL
    known = a.hand in ("L", "R") and b.hand in ("L", "R")
    hand_diff = (int(a.hand == "L") - int(b.hand == "L")) if known else 0
    righty = a if a.hand == "R" else b
    exp = np.log1p(righty.n_vs_L) if hand_diff != 0 else 0.0
    elo_diff = blend(a) - blend(b)
    x = {
        "elo_diff_100": elo_diff / 100, "elo_x_bo5": elo_diff / 100 * bo5, "log_rank_ratio": np.log(rb / ra),
        "surf_winrate_diff": rate(a) - rate(b), "hand_diff": hand_diff,
        "hand_x_clay": hand_diff * (surface == "Clay"), "hand_x_grass": hand_diff * (surface == "Grass"),
        "hand_x_exp": hand_diff * exp,
    }
    return pd.DataFrame([x]), elo_diff


def predict(a, b, surface, bo5):
    X, elo_diff = features(a, b, surface, bo5)
    return {
        "elo": 1 / (1 + 10 ** (-elo_diff / 400)),
        "base": float(lr_base.predict_proba(X[BASE])[0, 1]),
        "hand": float(lr_hand.predict_proba(X[HAND])[0, 1]),
        "hand_diff": int(X.hand_diff[0]),
    }


# ----------------------------------------------------------------- style
def css(surface):
    court, surround, _ = COURT[surface]
    st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Barlow+Condensed:wght@500;600;700;800&family=Barlow:wght@400;500;600&display=swap');
html, body, [class*="css"], .stMarkdown, p, label, .stTextInput, .stSelectbox {{ font-family: 'Barlow', sans-serif; }}
h1, h2, h3, .cond {{ font-family: 'Barlow Condensed', sans-serif !important; letter-spacing: .01em; }}
.block-container {{ padding-top: 3.6rem; max-width: 1240px; }}
.masthead {{ display:flex; align-items:baseline; gap:14px; flex-wrap:wrap; border-bottom:4px solid {surround}; padding-bottom:8px; margin-bottom:14px; }}
.masthead .t {{ font-family:'Barlow Condensed'; font-weight:800; font-size:40px; line-height:1; color:var(--text-color, {INK}); }}
.masthead .t span {{ background:{BALL}; color:{INK}; padding:0 8px; border-radius:4px; }}
.masthead .s {{ font-size:15px; opacity:.75; }}
.court-wrap {{ border-radius:14px; overflow:hidden; box-shadow:0 10px 24px rgba(0,0,0,.18); }}
.board {{ background:{INK}; color:#fff; border-radius:12px; padding:14px 18px; margin-top:14px; font-family:'Barlow Condensed'; }}
.board .row {{ display:grid; grid-template-columns: 34px minmax(0,1fr) 64px 70px 84px 96px; align-items:center; gap:8px; padding:6px 0; }}
.board .row + .row {{ border-top:1px solid rgba(255,255,255,.12); }}
.board .hd {{ font-size:13px; letter-spacing:.06em; color:#9fb0bd; text-transform:uppercase; padding-bottom:2px; }}
.board .nm {{ font-size:26px; font-weight:700; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }}
.board .num {{ font-size:22px; text-align:right; font-variant-numeric:tabular-nums; }}
.board .pct {{ font-size:34px; font-weight:800; color:{BALL}; text-align:right; font-variant-numeric:tabular-nums; }}
.board .ball {{ width:18px; height:18px; border-radius:50%; background:{BALL}; box-shadow: inset -3px -3px 0 rgba(0,0,0,.18); margin:auto; }}
.hand {{ display:inline-block; font-family:'Barlow Condensed'; font-weight:700; font-size:14px; padding:1px 8px; border-radius:20px; margin-left:8px; vertical-align:middle; }}
.hand.L {{ background:{BALL}; color:{INK}; }} .hand.R {{ background:#d9dee3; color:{INK}; }}
.split {{ display:flex; height:16px; border-radius:8px; overflow:hidden; margin:12px 0 4px; }}
.split div {{ height:100%; }}
.delta {{ border:2px solid {surround}; border-radius:12px; padding:14px 16px; }}
.delta .big {{ font-family:'Barlow Condensed'; font-size:44px; font-weight:800; line-height:1; }}
.delta .lbl {{ font-size:14px; opacity:.75; }}
.card {{ border:1px solid rgba(128,128,128,.28); border-top:6px solid {court}; border-radius:12px; padding:14px 16px 10px; height:100%; }}
.card .nm {{ font-family:'Barlow Condensed'; font-size:28px; font-weight:700; line-height:1.1; }}
.card .meta {{ font-size:14px; opacity:.75; margin-bottom:10px; }}
.card .sec {{ font-family:'Barlow Condensed'; font-size:15px; letter-spacing:.06em; text-transform:uppercase; opacity:.7; margin:10px 0 4px; }}
.elo-row {{ display:grid; grid-template-columns:56px minmax(0,1fr) 52px; gap:8px; align-items:center; font-size:14px; margin:3px 0; }}
.elo-row .bar {{ height:10px; border-radius:5px; background:rgba(128,128,128,.18); overflow:hidden; }}
.elo-row .bar div {{ height:100%; border-radius:5px; }}
.elo-row .v {{ text-align:right; font-variant-numeric:tabular-nums; }}
.stats {{ display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:6px; }}
.stat {{ background:rgba(128,128,128,.09); border-radius:8px; padding:6px 8px; }}
.stat b {{ display:block; font-family:'Barlow Condensed'; font-size:22px; font-variant-numeric:tabular-nums; }}
.stat span {{ font-size:12.5px; opacity:.75; }}
.note {{ font-size:13px; opacity:.7; }}
@media (max-width: 640px) {{
  .board .row {{ grid-template-columns: 22px minmax(0,1fr) 70px; }}
  .board .row > :nth-child(3), .board .row > :nth-child(4), .board .row > :nth-child(5) {{ display:none; }}
  .board .nm {{ font-size:21px; }}
}}
</style>""", unsafe_allow_html=True)


def court_svg(surface, a_name, b_name, pa):
    """Top-down court in the surface's colours; each half carries a player and their win chance."""
    court, surround, _ = COURT[surface]
    W, H = 900, 380
    x0, x1, y0, y1 = 90, 810, 50, 330          # doubles box
    sy0, sy1 = 85, 295                          # singles sidelines
    svc_l, svc_r, mid = 270, 630, 450
    line = 'stroke="#fff" stroke-width="4" fill="none"'
    fav = 0 if pa >= 0.5 else 1
    def half(cx, name, p, win):
        return (f'<text x="{cx}" y="170" text-anchor="middle" font-family="Barlow Condensed" font-weight="700" '
                f'font-size="34" fill="#fff">{escape(name)}</text>'
                f'<text x="{cx}" y="242" text-anchor="middle" font-family="Barlow Condensed" font-weight="800" '
                f'font-size="72" fill="{BALL if win else "#ffffff"}" fill-opacity="{1 if win else .8}">{p:.0%}</text>')
    return f"""<div class="court-wrap"><svg viewBox="0 0 {W} {H}" width="100%" role="img" aria-label="Court showing {escape(a_name)} {pa:.0%} vs {escape(b_name)} {1-pa:.0%}">
<defs><linearGradient id="sh" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#fff" stop-opacity=".10"/><stop offset="1" stop-color="#000" stop-opacity=".12"/></linearGradient></defs>
<rect width="{W}" height="{H}" fill="{surround}"/>
<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" fill="{court}"/>
<rect width="{W}" height="{H}" fill="url(#sh)"/>
<rect x="{x0}" y="{y0}" width="{x1-x0}" height="{y1-y0}" {line}/>
<line x1="{x0}" y1="{sy0}" x2="{x1}" y2="{sy0}" {line}/><line x1="{x0}" y1="{sy1}" x2="{x1}" y2="{sy1}" {line}/>
<line x1="{svc_l}" y1="{sy0}" x2="{svc_l}" y2="{sy1}" {line}/><line x1="{svc_r}" y1="{sy0}" x2="{svc_r}" y2="{sy1}" {line}/>
<line x1="{svc_l}" y1="190" x2="{svc_r}" y2="190" {line}/>
<line x1="{x0}" y1="190" x2="{x0+12}" y2="190" {line}/><line x1="{x1-12}" y1="190" x2="{x1}" y2="190" {line}/>
<line x1="{mid}" y1="{y0-14}" x2="{mid}" y2="{y1+14}" stroke="#f4f4f4" stroke-width="7"/>
<line x1="{mid}" y1="{y0-14}" x2="{mid}" y2="{y1+14}" stroke="#222" stroke-width="2" stroke-dasharray="3 5" opacity=".5"/>
<circle cx="{mid - 120 if fav == 0 else mid + 120}" cy="300" r="11" fill="{BALL}" stroke="#fff" stroke-width="2"/>
{half(180 + 0, a_name, pa, fav == 0)}{half(720, b_name, 1 - pa, fav == 1)}
<text x="{W/2}" y="{H-14}" text-anchor="middle" font-family="Barlow Condensed" font-size="18" fill="#fff" fill-opacity=".85">{surface.upper()} COURT</text>
</svg></div>"""


def hand_badge(h):
    lab = {"L": "LEFTY", "R": "RIGHTY"}.get(h, "?")
    return f'<span class="hand {escape(str(h))}">{lab}</span>'


def fmt_rank(r):
    return "—" if pd.isna(r) else f"{int(r)}"


def wl(w, n):
    return f"{int(w)}–{int(n - w)}" + (f" ({w / n:.0%})" if n else "")


def player_card(p, surface):
    elos = [("Overall", p.elo)] + [(s, p[f"elo_{s}"]) for s in SURFACES]
    rows = ""
    for lab, v in elos:
        col = COURT[lab][0] if lab in COURT else "#555"
        w = np.clip((v - 1300) / (2350 - 1300), 0.02, 1) * 100
        rows += f'<div class="elo-row"><span>{lab}</span><div class="bar"><div style="width:{w:.0f}%;background:{col}"></div></div><span class="v">{v:.0f}</span></div>'
    if (p.name, surface) in serve.index:
        s = serve.loc[(p.name, surface)]
        broken = s.bpFaced - s.bpSaved
        stats = [(f"{s.ace / s.svpt:.1%}", "aces / serve pt"), (f"{s['1stWon'] / s['1stIn']:.1%}", "1st-serve pts won"),
                 (f"{(s.SvGms - broken) / s.SvGms:.1%}", "service games held")]
    else:
        stats = [("—", "aces / serve pt"), ("—", "1st-serve pts won"), ("—", "service games held")]
    stat_html = "".join(f'<div class="stat"><b>{v}</b><span>{l}</span></div>' for v, l in stats)
    recs = [(f"On {surface.lower()}", p[f"wins_{surface}"], p[f"n_{surface}"]), ("vs lefties", p.wins_vs_L, p.n_vs_L), ("vs righties", p.wins_vs_R, p.n_vs_R)]
    rec_html = "".join(f'<div class="stat"><b>{wl(w, n)}</b><span>{l}</span></div>' for l, w, n in recs)
    age = "" if pd.isna(p.age) else f" · age {p.age:.0f} at last match"
    ht = "" if pd.isna(p.ht) else f" · {p.ht:.0f} cm"
    return f"""<div class="card"><div class="nm">{escape(p["name"])}{hand_badge(p.hand)}</div>
<div class="meta">{escape(str(p.ioc))} · ATP rank {fmt_rank(p["rank"])}{ht}{age}</div>
<div class="sec">Elo rating</div>{rows}
<div class="sec">Record 2015–2025</div><div class="stats">{rec_html}</div>
<div class="sec">Serve on {surface.lower()}, career</div><div class="stats">{stat_html}</div></div>"""


# ----------------------------------------------------------------- controls
recent = ps[ps.date >= "2024-01-01"].sort_values("elo", ascending=False)
labels = lambda df: {pid: f'{r["name"]}  ({"L" if r.hand == "L" else "R"} · {r.elo:.0f})' for pid, r in df.iterrows()}

surface = st.session_state.get("surface", "Grass")
css(surface)
st.markdown('<div class="masthead"><div class="t">LEFTY <span>LAB</span></div>'
            '<div class="s">ATP pre-match win probability, with and without handedness. Built on 26,795 tour matches, 2015–2025.</div></div>',
            unsafe_allow_html=True)

tab_pred, tab_find, tab_board = st.tabs(["🎾  Match predictor", "📊  Lefty findings", "🏆  Lefty leaderboard"])

with tab_pred:
    c1, c2, c3, c4 = st.columns([3, 3, 2.4, 1.6])
    with c4:
        show_all = st.toggle("All players", value=False, help="Off: players active in 2024–25. On: everyone since 2015.")
    pool = ps.sort_values("elo", ascending=False) if show_all else recent
    lab = labels(pool)
    ids = list(lab)
    def default(name, fallback):
        hit = pool.index[pool["name"] == name]
        return ids.index(hit[0]) if len(hit) else fallback
    with c1:
        a_id = st.selectbox("Player A", ids, index=default("Jack Draper", 0), format_func=lab.get, key="a")
    with c2:
        b_id = st.selectbox("Player B", ids, index=default("Jannik Sinner", 1), format_func=lab.get, key="b")
    with c3:
        surface = st.segmented_control("Surface", SURFACES, default="Grass", key="surface") or "Grass"
        bo5 = st.toggle("Best of 5 (Grand Slam)", value=True)

    if a_id == b_id:
        st.info("Pick two different players.")
        st.stop()
    a, b = ps.loc[a_id], ps.loc[b_id]
    use_hand = st.toggle("Include handedness in the model", value=True,
                         help="Switches between the Base and the Base + Hand logistic models from notebook 03.")
    pr = predict(a, b, surface, int(bo5))
    pa = pr["hand"] if use_hand else pr["base"]

    st.markdown(court_svg(surface, a["name"], b["name"], pa), unsafe_allow_html=True)

    court, surround, _ = COURT[surface]
    board = '<div class="board"><div class="row hd"><span></span><span>Player</span><span style="text-align:right">Rank</span><span style="text-align:right">Elo</span><span style="text-align:right">{} Elo</span><span style="text-align:right">Win</span></div>'.format(surface)
    for p, prob in ((a, pa), (b, 1 - pa)):
        ball = '<div class="ball"></div>' if prob >= 0.5 else ""
        board += (f'<div class="row"><span>{ball}</span><span class="nm">{escape(p["name"])}{hand_badge(p.hand)}</span>'
                  f'<span class="num">{fmt_rank(p["rank"])}</span><span class="num">{p.elo:.0f}</span>'
                  f'<span class="num">{p[f"elo_{surface}"]:.0f}</span><span class="pct">{prob:.1%}</span></div>')
    board += "</div>"
    st.markdown(board, unsafe_allow_html=True)
    st.markdown(f'<div class="split"><div style="width:{pa*100:.1f}%;background:{court}"></div><div style="width:{(1-pa)*100:.1f}%;background:{INK}"></div></div>'
                f'<div class="note">Model: logistic regression trained on 2016–2023 · Elo formula alone says {pr["elo"]:.1%} for {escape(a["name"])}.</div>',
                unsafe_allow_html=True)

    st.write("")
    d1, d2 = st.columns([1, 2])
    shift = (pr["hand"] - pr["base"]) * 100
    with d1:
        if pr["hand_diff"] == 0:
            msg, sub = f"{shift:+.1f} pts", "Same-handed match: hand features are zero, but the separately fitted models can differ."
        else:
            lefty = a if pr["hand_diff"] == 1 else b
            lefty_shift = shift if pr["hand_diff"] == 1 else -shift
            msg, sub = f"{lefty_shift:+.1f} pts", f"How much knowing handedness moves {escape(lefty['name'])}'s (the lefty's) chance."
        st.markdown(f'<div class="delta"><div class="lbl">Handedness effect</div><div class="big">{msg}</div><div class="lbl">{sub}</div></div>',
                    unsafe_allow_html=True)
    with d2:
        st.markdown(f"""
**Without handedness:** {escape(a['name'])} {pr['base']:.1%} · **With handedness:** {pr['hand']:.1%}

In the 2024–25 test set, adding handedness did not improve logistic-model log loss; accuracy changed only slightly. Model training features use a 21-day tournament-start buffer.
A typical left-vs-right prediction moves by about 1 point. The toggle above lets you see that for this matchup.
""")

    st.write("")
    p1, p2 = st.columns(2)
    p1.markdown(player_card(a, surface), unsafe_allow_html=True)
    p2.markdown(player_card(b, surface), unsafe_allow_html=True)

    h2h = matches[((matches.winner_id == a_id) & (matches.loser_id == b_id)) | ((matches.winner_id == b_id) & (matches.loser_id == a_id))]
    st.markdown(f"### Head-to-head  ·  {escape(a['name'])} {(h2h.winner_id == a_id).sum()} – {(h2h.winner_id == b_id).sum()} {escape(b['name'])}")
    if len(h2h):
        st.dataframe(h2h.sort_values("tourney_date", ascending=False)[["tourney_date", "tourney_name", "surface", "round", "winner_name", "score"]]
                     .rename(columns={"tourney_date": "Date", "tourney_name": "Tournament", "surface": "Surface", "round": "Round", "winner_name": "Winner", "score": "Score"}),
                     hide_index=True, width="stretch",
                     column_config={"Date": st.column_config.DateColumn(format="YYYY-MM-DD")})
    else:
        st.caption("These two have not met in a completed tour-level match in 2015–2025.")

with tab_find:
    raw = results["raw_win_rates"].set_index("surface")
    adj = results["equal_strength_edge"].set_index("surface")
    st.markdown("### At equal strength, lefties win about half the time on every surface")
    fig = go.Figure()
    for i, s in enumerate(SURFACES):
        col = COURT[s][2]
        fig.add_trace(go.Scatter(x=[s], y=[raw.loc[s, "lefty win %"]], mode="markers", marker=dict(symbol="square", size=13, color=col, opacity=.45),
                                 error_y=dict(type="data", symmetric=False, array=[raw.loc[s, "95% CI high"] - raw.loc[s, "lefty win %"]],
                                              arrayminus=[raw.loc[s, "lefty win %"] - raw.loc[s, "95% CI low"]], color=col, thickness=2),
                                 name="Raw" if i == 0 else None, showlegend=i == 0, legendgroup="raw", offsetgroup="raw",
                                 hovertemplate=f"{s} raw: %{{y:.1f}}%<extra></extra>"))
        e = adj.loc[s]
        fig.add_trace(go.Scatter(x=[s], y=[100 * e["lefty win prob at equal strength"]], mode="markers", marker=dict(size=15, color=col, line=dict(color="white", width=2)),
                                 error_y=dict(type="data", symmetric=False, array=[100 * (e["95% CI high"] - e["lefty win prob at equal strength"])],
                                              arrayminus=[100 * (e["lefty win prob at equal strength"] - e["95% CI low"])], color=col, thickness=3),
                                 name="Equal strength" if i == 0 else None, showlegend=i == 0, legendgroup="adj", offsetgroup="adj",
                                 hovertemplate=f"{s} at equal strength: %{{y:.1f}}%<extra></extra>"))
    fig.add_hline(y=50, line_dash="dash", line_color="#888", annotation_text="no edge", annotation_position="top left")
    fig.update_layout(height=380, scattermode="group", margin=dict(l=10, r=10, t=10, b=10), yaxis=dict(title="Lefty win % vs righties", range=[42, 58], ticksuffix="%"),
                      legend=dict(orientation="h", y=1.08), font=dict(family="Barlow"))
    st.plotly_chart(fig, width="stretch")
    st.caption("Squares: raw win rate (2015–25). Circles: logistic model controlling for Elo and ranking (2016–25). Bars: 95% CI, clustered by lefty.")

    f1, f2 = st.columns(2)
    with f1:
        st.markdown("#### Robustness")
        rob = results["robustness"].copy()
        for s in SURFACES:
            rob[s] = (rob[s] * 100).round(1).astype(str) + "%"
        rob["Grass − Hard p-value"] = rob["Grass − Hard p-value"].round(2)
        st.dataframe(rob.rename(columns={"specification": "Specification", "matches": "Matches"}), hide_index=True, width="stretch")
    with f2:
        st.markdown("#### Prediction test (2024–25)")
        mt = metrics[metrics.subset == "Left-vs-right only"].drop(columns="subset").round(4)
        st.dataframe(mt.rename(columns={"model": "Model (left-vs-right matches)"}), hide_index=True, width="stretch")
    st.caption("Lower log loss and Brier are better. Compare the models on the same test matches; small differences may be uncertain.")

    st.markdown("#### Serve: lefty − righty at equal strength (percentage points)")
    sg = results["serve_gaps"]
    fig2 = go.Figure()
    for s in SURFACES:
        d = sg[sg.surface == s]
        fig2.add_trace(go.Bar(x=d.measure, y=d["gap at equal strength"], name=s, marker_color=COURT[s][2],
                              error_y=dict(type="data", symmetric=False, array=d["95% CI high"] - d["gap at equal strength"],
                                           arrayminus=d["gap at equal strength"] - d["95% CI low"], color="#555", thickness=1.5),
                              hovertemplate=s + " · %{x}: %{y:+.2f} pts<extra></extra>"))
    fig2.add_hline(y=0, line_color="#888")
    fig2.update_layout(barmode="group", height=340, margin=dict(l=10, r=10, t=10, b=10), yaxis_title="pts", legend=dict(orientation="h", y=1.1), font=dict(family="Barlow"))
    st.plotly_chart(fig2, width="stretch")
    st.caption("Lefties hit slightly fewer aces and win slightly fewer first-serve points; holds are level. Full analysis: 04_analysis.ipynb.")

with tab_board:
    st.markdown("### Left-handers active in 2022–25, by latest Elo")
    lefties = ps[(ps.hand == "L") & (ps.date >= "2022-01-01")].sort_values("elo", ascending=False).copy()
    lefties["last match"] = lefties.date.dt.date
    lefties["vs righties"] = [wl(w, n) for w, n in zip(lefties.wins_vs_R, lefties.n_vs_R)]
    lefties["vs lefties"] = [wl(w, n) for w, n in zip(lefties.wins_vs_L, lefties.n_vs_L)]
    lefties["win % vs R"] = np.where(lefties.n_vs_R > 0, lefties.wins_vs_R / lefties.n_vs_R.replace(0, np.nan) * 100, np.nan)
    best = lefties[[f"elo_{s}" for s in SURFACES]].idxmax(axis=1).str.replace("elo_", "")
    lefties["best surface"] = best
    view = lefties[["name", "ioc", "last match", "rank", "elo", "elo_Hard", "elo_Clay", "elo_Grass", "best surface", "vs righties", "win % vs R", "vs lefties"]].round(0)
    st.dataframe(view.rename(columns={"name": "Player", "ioc": "Country", "rank": "ATP rank", "elo": "Elo", "elo_Hard": "Hard Elo", "elo_Clay": "Clay Elo", "elo_Grass": "Grass Elo"}),
                 hide_index=True, width="stretch", height=560,
                 column_config={"win % vs R": st.column_config.ProgressColumn("Win % vs righties", min_value=0, max_value=100, format="%.0f%%"),
                                "last match": st.column_config.DateColumn("Last match", format="YYYY-MM-DD")})
    st.caption(f"{len(lefties)} left-handers played a tour-level match in 2022–25. Elo and ATP rank are as of each player's last match, so check the Last match column for players who have stopped playing. Records count completed tour-level matches since 2015.")

st.markdown('<div class="note" style="margin-top:24px">Data: TennisMyLife ATP database, 2015–2025. Player histories are a historical snapshot, not current live ratings. Training histories use a 21-day tournament-start buffer.</div>', unsafe_allow_html=True)
