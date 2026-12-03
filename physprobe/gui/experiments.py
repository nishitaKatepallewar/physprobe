"""Experiments: one explorer page per experiment in FINDINGS.md.

Every page reads the result tables under docs/results/ (committed with the repository, so the
hosted explorer shows them too), states the question, shows the result as an interactive
chart, and gives the answer in a sentence. Figures are built by `fig_*` functions that take
the results folder, so they can be tested without Streamlit.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from ..plots import CAT, INK, MUTED
from .figures import AXIS, FONT, _base

RESULTS = Path(__file__).resolve().parents[2] / "docs" / "results"
REPO = "https://github.com/nishitaKatepallewar/physprobe"

# The paper's Fig. 2c (V-JEPA 2-L), read off the figure by eye: approximate.
PAPER = {"direction_deg": [0.22, 0.33, 0.38, 0.53, 0.52, 0.67, 0.55, 0.50, 0.95, 0.93, 0.94],
         "speed": [0.84, 0.85, 0.86, 0.86, 0.90, 0.90, 0.88, 0.87, 0.96, 0.96, 0.96]}
PAPER_STYLE = dict(color="#55606b", width=2, dash="dash")


def _csv(root: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(Path(root) / name)


def _curve(df: pd.DataFrame, target: str, col: str = "r2_mean") -> tuple:
    g = df[df.target == target].sort_values("layer")
    return g.layer.to_numpy(), g[col].to_numpy()


def _line(fig, x, y, name, color, dash="solid", width=2.2, markers=True, **kw):
    fig.add_trace(go.Scatter(x=x, y=y, name=name, mode="lines+markers" if markers else "lines",
                             line=dict(color=color, width=width, dash=dash),
                             marker=dict(size=6, line=dict(color="white", width=1)),
                             hovertemplate=f"{name}<br>layer %{{x}}: %{{y:.2f}}<extra></extra>"), **kw)


def _paper(fig, target, **kw):
    if target in PAPER:
        y = PAPER[target]
        fig.add_trace(go.Scatter(x=list(range(len(y))), y=y, name="paper, Fig. 2c (read off, approx.)",
                                 mode="lines", line=PAPER_STYLE,
                                 hovertemplate="paper<br>layer %{x}: %{y:.2f}<extra></extra>"), **kw)


def _finish(fig, ytitle, yrange=None, height=430, xtitle="layer"):
    fig.update_xaxes(title_text=xtitle)
    fig.update_yaxes(title_text=ytitle)
    if yrange:
        fig.update_yaxes(range=yrange)
    fig = _base(fig, height)
    fig.update_layout(legend=dict(orientation="h", y=-0.22, x=0, yanchor="top"))
    return fig


def _stages(fig, spans):
    """Shade alternate spans and label each one above the plot."""
    for i, (x0, x1, label) in enumerate(spans):
        if i % 2 == 1:
            fig.add_vrect(x0=x0 - 0.5, x1=x1 + 0.5, fillcolor="#eef2f4", opacity=0.8, line_width=0, layer="below")
        fig.add_annotation(x=(x0 + x1) / 2, y=1.02, xref="x", yref="paper", yanchor="bottom", text=label,
                           showarrow=False, font=dict(family=FONT, size=12, color=MUTED))


# ------------------------------------------------------------------ figures


def fig_token_motion(root=RESULTS, target="direction_deg"):
    fig = go.Figure()
    col = {"direction_deg": "direction_deg", "speed": "speed"}[target]
    x, y = _curve(_csv(root, "velocity_probe.csv"), target)
    _line(fig, x, y, "ordinary videos, trained", CAT[0])
    x, y = _curve(_csv(root, "velocity_probe_random.csv"), target)
    _line(fig, x, y, "ordinary videos, random weights", CAT[0], dash="dot", width=1.8)
    s = _csv(root, "velocity_stepped_probe_r2.csv")
    _line(fig, s.layer, s[col], "stepped videos, trained", CAT[1])
    r = _csv(root, "velocity_stepped_probe_random_r2.csv")
    _line(fig, r.layer, r[col], "stepped videos, random weights", CAT[1], dash="dot", width=1.8)
    _paper(fig, target)
    return _finish(fig, "R² (cross-validated)", [-0.1, 1.02])


def fig_paper_renderer(root=RESULTS, target="direction_deg"):
    d = _csv(root, "kubric_direction_speed_layers0-8.csv")
    d = d[d.target == target]
    L = [c for c in d.columns if c.startswith("L")]
    fig = go.Figure()
    i = 0
    for _, r in d.iterrows():
        x = [int(c[1:]) for c in L]
        y = r[L].astype(float).to_numpy()
        if r.source.startswith("paper"):
            fig.add_trace(go.Scatter(x=x, y=y, name="paper, Fig. 2c (read off, approx.)", mode="lines",
                                     line=PAPER_STYLE))
            continue
        name = f"{r.renderer}, {r.layer_numbering.split(' (')[0]} numbering, {r.probe}"
        stepped = "stepped" in r.renderer
        _line(fig, x, y, name, CAT[(i % 6) + (1 if stepped else 0)], dash="solid" if "Kubric" in r.renderer else "dot")
        i += 1
    return _finish(fig, "R² (cross-validated)", [-0.05, 1.02], height=480)


def fig_magnitudes(root=RESULTS):
    a = _csv(root, "acceleration_probe.csv")
    s = _csv(root, "velocity_direction_L0_by_speed.csv")
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=["Acceleration videos: R² by layer",
                                        "Direction at layer 0, by speed"])
    for i, (t, name) in enumerate([("accel", "acceleration (size)"), ("ax,ay", "acceleration (x, y)"),
                                   ("direction_deg", "direction")]):
        x, y = _curve(a, t)
        _line(fig, x, y, name, CAT[i + 2], row=1, col=1)
    lab = [f"{v} m/s ({p} px)" for v, p in zip(s.speed_m_s, s.pixels_per_frame_224)]
    fig.add_trace(go.Bar(x=lab, y=s.r2_pretrained, name="trained", marker_color=CAT[0]), row=1, col=2)
    fig.add_trace(go.Bar(x=lab, y=s.r2_random, name="random weights", marker_color="#9cc3f0"), row=1, col=2)
    fig.update_xaxes(title_text="layer", row=1, col=1)
    fig.update_xaxes(title_text="speed (movement per frame)", row=1, col=2)
    fig.update_yaxes(range=[0, 1.02])
    for an in fig.layout.annotations:
        an.font = dict(family=FONT, size=13, color=INK)
    return _finish(fig, "R²", height=440)


def fig_rotation(root=RESULTS, videos="kubric ordinary", metric="r2"):
    d = _csv(root, "rotation_transfer.csv")
    d = d[(d.videos == videos) & (d.metric.str.startswith("r2" if metric == "r2" else "angular"))]
    L = [c for c in d.columns if c.startswith("L")]
    fig = go.Figure()
    if videos == "kubric ordinary":
        _stages(fig, [(0, 2, "layers 0–2"), (3, 7, "layers 3–7"), (8, 23, "layer 8 on")])
    colors = {90.0: CAT[2], 45.0: CAT[1], 22.5: CAT[6]}
    names = {90.0: "rotated 90° (grid unchanged)", 45.0: "rotated 45° (straight becomes diagonal)",
             22.5: "rotated 22.5° (angles never trained on)"}
    for _, r in d.sort_values("rotation_deg", ascending=False).iterrows():
        rot = float(r.rotation_deg)
        _line(fig, list(range(len(L))), r[L].astype(float).to_numpy(), names[rot], colors[rot])
    if metric == "r2":
        fig = _finish(fig, "R² on rotated videos (clipped at −1)", [-1.05, 1.05])
        fig.update_layout(margin=dict(t=48))
        return fig
    fig.add_hline(y=22.5, line=dict(color=AXIS, dash="dot"),
                  annotation_text="snapping to the nearest trained angle", annotation_position="top right")
    fig = _finish(fig, "mean angular error (degrees)", [0, 95])
    fig.update_layout(margin=dict(t=48))
    return fig


def fig_learned(root=RESULTS):
    rnd = _csv(root, "random_weights_kubric_intphys.csv")
    kub = _csv(root, "kubric_direction_speed_layers0-8.csv")
    ip = _csv(root, "intphys_probe_paired.csv").set_index("layer")
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=["Direction, Kubric stepped videos (R²)",
                                        "Possible vs impossible, IntPhys (paired accuracy)"])
    layers = [0, 8, 12, 23]
    rk = rnd[(rnd.set == "kubric stepped") & (rnd.target == "direction_deg")].iloc[0]
    tk = rnd[(rnd.set == "kubric stepped") & (rnd.weights == "pretrained")].iloc[0]
    xs = [f"layer {l}" for l in layers]
    fig.add_trace(go.Bar(x=xs, y=[tk[f"L{l}"] for l in layers], name="trained", marker_color=CAT[0]), row=1, col=1)
    fig.add_trace(go.Bar(x=xs, y=[rk[f"L{l}"] for l in layers], name="random weights", marker_color="#9cc3f0"),
                  row=1, col=1)
    ri = rnd[(rnd.set.str.startswith("intphys")) & (rnd.metric.str.startswith("paired"))].iloc[0]
    fig.add_trace(go.Bar(x=xs, y=[ip.loc[l, "paired_accuracy_mean"] for l in layers], name="trained",
                         marker_color=CAT[0], showlegend=False), row=1, col=2)
    fig.add_trace(go.Bar(x=xs, y=[ri[f"L{l}"] for l in layers], name="random weights", marker_color="#9cc3f0",
                         showlegend=False), row=1, col=2)
    fig.add_hline(y=0.5, line=dict(color=AXIS, dash="dot"), row=1, col=2)
    fig.update_yaxes(range=[0, 1.02], row=1, col=1)
    fig.update_yaxes(range=[0.4, 1.0], row=1, col=2)
    for an in fig.layout.annotations:
        an.font = dict(family=FONT, size=13, color=INK)
    _ = kub
    return _finish(fig, "", height=420, xtitle="")


def fig_temporal_order(root=RESULTS):
    fig = go.Figure()
    for name, f, c, dash in [("frames shuffled inside tokens", "shuffled_frames_probe.csv", CAT[3], "solid"),
                             ("whole tokens shuffled", "shuffled_pairs_probe.csv", CAT[0], "solid"),
                             ("whole tokens shuffled, local attention removed at layers 5–6",
                              "ablate_shuffle_L5-6_combined.csv", CAT[0], "dot")]:
        x, y = _curve(_csv(root, f), "shuffled", "accuracy_mean")
        _line(fig, x, y, name, c, dash=dash)
    fig.add_hline(y=0.5, line=dict(color=AXIS, dash="dot"))
    return _finish(fig, "accuracy: intact vs shuffled", [0.4, 1.02])


def fig_attention(root=RESULTS):
    a = _csv(root, "attention_distance.csv")
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=["Spatial distance (patches)", "Temporal distance (tubelets)"])
    for col, k, c in [(1, "spatial", CAT[0]), (2, "temporal", CAT[1])]:
        lo, hi = a[f"{k}_min_head"], a[f"{k}_max_head"] if f"{k}_max_head" in a else a[f"{k}_mean"]
        fig.add_trace(go.Scatter(x=np.r_[a.layer, a.layer[::-1]], y=np.r_[hi, lo[::-1]], fill="toself",
                                 fillcolor=c, opacity=0.15, line=dict(width=0), hoverinfo="skip",
                                 showlegend=False), row=1, col=col)
        _line(fig, a.layer, a[f"{k}_mean"], f"{k}: mean over heads", c, row=1, col=col)
        _line(fig, a.layer, lo, f"{k}: most local head", c, dash="dot", width=1.6, row=1, col=col)
    for an in fig.layout.annotations:
        an.font = dict(family=FONT, size=13, color=INK)
    return _finish(fig, "mean attention distance")


def fig_ablations(root=RESULTS):
    d = _csv(root, "ablation_summary_L10.csv")
    fig = make_subplots(rows=1, cols=2, shared_yaxes=True, horizontal_spacing=0.04,
                        subplot_titles=["Direction R² at layer 10", "Speed R² at layer 10"])
    for col, (b, a) in enumerate([("dir_base", "dir_abl"), ("spd_base", "spd_abl")], start=1):
        fig.add_trace(go.Bar(y=d.run, x=d[b], orientation="h", name="intact", marker_color="#9cc3f0",
                             showlegend=col == 1), row=1, col=col)
        fig.add_trace(go.Bar(y=d.run, x=d[a], orientation="h", name="local attention removed",
                             marker_color=CAT[0], showlegend=col == 1), row=1, col=col)
        fig.update_xaxes(range=[0, 1.02], row=1, col=col)
    for an in fig.layout.annotations:
        an.font = dict(family=FONT, size=13, color=INK)
    fig = _finish(fig, "", height=460, xtitle="R²")
    fig.update_layout(barmode="group", margin=dict(l=250))
    return fig


def fig_dimensions(root=RESULTS):
    o = _csv(root, "velocity_dimension_by_layer.csv")
    s = _csv(root, "velocity_stepped_dimension.csv")
    fig = go.Figure()
    for i, (df, lab, dash) in enumerate([(o, "ordinary", "solid"), (s, "stepped", "dot")]):
        for j, task in enumerate(["direction", "speed"]):
            g = df[df.task == task].sort_values("layer")
            _line(fig, g.layer, g.probe_sequence_dim, f"{task}, {lab} videos", CAT[j], dash=dash)
    return _finish(fig, "dimensions (orthogonal probes until chance)", [0, None])


def fig_ring(root=RESULTS):
    m = _csv(root, "stepped24_manifold_direction.csv")
    fig = go.Figure()
    _line(fig, m.layer, m.reliability, "reliability of the direction structure", CAT[6])
    _line(fig, m.layer, m.harmonic1, "first harmonic (a ring)", CAT[0])
    _line(fig, m.layer, m.harmonic2, "second harmonic (opposite directions alike)", CAT[1])
    return _finish(fig, "share / reliability", [-0.1, 1.02])


def fig_intphys(root=RESULTS):
    p = _csv(root, "intphys_probe_paired.csv")
    rnd = _csv(root, "random_weights_kubric_intphys.csv")
    fig = go.Figure()
    _line(fig, p.layer, p.paired_accuracy_mean, "paired: each impossible video vs its own scene's possible ones",
          CAT[0])
    _line(fig, p.layer, p.accuracy_mean, "one video at a time", CAT[0], dash="dot")
    ri = rnd[(rnd.set.str.startswith("intphys")) & (rnd.metric.str.startswith("paired"))].iloc[0]
    fig.add_trace(go.Scatter(x=[0, 8, 12, 23], y=[ri.L0, ri.L8, ri.L12, ri.L23], name="paired, random weights",
                             mode="markers", marker=dict(size=10, color="#9cc3f0", symbol="diamond")))
    fig.add_hline(y=0.5, line=dict(color=AXIS, dash="dot"))
    return _finish(fig, "accuracy: possible vs impossible", [0.4, 1.0])


def fig_steering_probe(root=RESULTS, stimuli="velocity"):
    c = _csv(root, "steering_curves.csv")
    c = c[c.stimuli == stimuli]
    p = c[c.method == "probe subspace"].sort_values("dims")
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.12,
                        subplot_titles=["Error to the target, read at the steered layer",
                                        "After steering at layer 8: read at each later layer"])
    _line(fig, p.dims, p.mae_to_target_deg, "paper's method: probe subspace", CAT[0], row=1, col=1)
    for i, (_, r) in enumerate(c[c.method.str.startswith("mean")].iterrows()):
        fig.add_trace(go.Scatter(x=[r.dims], y=[r.mae_to_target_deg], mode="markers", name=r.method,
                                 marker=dict(size=11, color=CAT[1 + i], symbol="diamond")), row=1, col=1)
    none = c[c.method == "none"].mae_to_target_deg
    if len(none):
        fig.add_hline(y=float(none.iloc[0]), line=dict(color=AXIS, dash="dot"), row=1, col=1)
    g = _csv(root, "velocity_steering_propagation_L8.csv")
    for i, k in enumerate([c for c in g.columns if c != "layer"]):
        _line(fig, g.layer, g[k], k.replace("_", " "), [MUTED, CAT[1], CAT[0]][i % 3], row=1, col=2)
    fig.update_xaxes(title_text="dimensions steered", row=1, col=1)
    fig.update_xaxes(title_text="layer read", row=1, col=2)
    fig.update_yaxes(range=[0, 100])
    for an in fig.layout.annotations:
        an.font = dict(family=FONT, size=13, color=INK)
    return _finish(fig, "angular error to the target (deg)", xtitle=None)


def steering_table(root=RESULTS) -> pd.DataFrame:
    d = _csv(root, "steering_through_predictor.csv")
    pulls = d[[c for c in d.columns if c.startswith("pull_z_")]]
    out = pd.DataFrame({
        "videos": d.set.map({"velocity": "ordinary", "velocity_stepped": "stepped"}).fillna(d.set),
        "steer": d.steer.str.replace("_", " "), "layer": d.layer, "target": d.target_deg.astype(int).astype(str) + "°",
        "sample": np.where(d.seed == 0, "A", "B"), "size": d.shift_rel,
        "closer to target future (z)": d.approach_z, "gap shrinks (z)": d.gap_z,
        "beats every control (min z)": pulls.min(axis=1), "verdict": d.verdict})
    return out.sort_values(["videos", "steer", "layer", "target", "sample", "size"], kind="stable",
                           ignore_index=True)


def fig_steering_predictor(root=RESULTS):
    t = steering_table(root)
    lab = [f"{r.videos}, {r.steer}, L{r.layer}, {r.target}, size {r.size:.2f}, sample {r.sample}"
           for r in t.itertuples()]
    fig = make_subplots(rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.03,
                        subplot_titles=["Closer to the target video's future<br>than without steering (z ≤ −2)",
                                        "Closer to it than to its own<br>future (z ≤ −2)",
                                        "More than every same-size<br>control (z ≥ +2)"])
    color = [CAT[2] if v == "PASS" else "#b9b8b0" for v in t.verdict]
    for col, k, thr in [(1, "closer to target future (z)", -2), (2, "gap shrinks (z)", -2),
                        (3, "beats every control (min z)", 2)]:
        fig.add_trace(go.Scatter(x=t[k], y=lab, mode="markers", marker=dict(size=10, color=color,
                                 line=dict(color="white", width=1)), showlegend=False,
                                 hovertemplate="%{y}<br>z = %{x:.1f}<extra></extra>"), row=1, col=col)
        fig.add_vline(x=thr, line=dict(color=CAT[7], dash="dot"), row=1, col=col)
        fig.add_vline(x=0, line=dict(color=AXIS), row=1, col=col)
    for an in fig.layout.annotations:
        an.font = dict(family=FONT, size=12, color=INK)
    fig = _base(fig, 120 + 28 * len(t), legend=False)
    fig.update_layout(margin=dict(l=420, t=70))
    fig.update_yaxes(autorange="reversed")
    return fig


# ------------------------------------------------------------------ pages

def _data_links(st, files):
    st.caption("Data: " + ", ".join(f"[{f}]({REPO}/blob/main/docs/results/{f})" for f in files)
               + f". Details: [FINDINGS.md]({REPO}/blob/main/FINDINGS.md).")


def _head(st, title, question, did):
    st.title(title)
    st.markdown(f"<p class='lede'><b>Question.</b> {question}</p>", unsafe_allow_html=True)
    st.markdown(f"**What was done.** {did}")


def _answer(st, text, caveat=None):
    st.markdown(f"<div class='readout'><span>Answer</span>{text}</div>", unsafe_allow_html=True)
    if caveat:
        st.caption(caveat)


def page_token_motion(st):
    _head(st, "Motion inside a token",
          "Can a ball's direction be read before the model has done any work?",
          "V-JEPA 2 turns every two frames into one token. Probes read direction at every layer for balls that "
          "move every frame (ordinary) and for balls that move only between tokens (stepped), with trained and "
          "with random weights.")
    target = st.radio("Variable", ["direction_deg", "speed"], horizontal=True,
                      format_func={"direction_deg": "direction", "speed": "speed"}.get)
    st.plotly_chart(fig_token_motion(target=target), width="stretch")
    _answer(st, "On ordinary videos direction is readable from layer 0 (R² 0.83), even with random weights: "
                "each token already holds the motion. Without that motion (stepped), direction appears only "
                "around layer 8, and only in the trained model.",
            "Our own renderer; the paper's curve is read off its figure by eye.")
    _data_links(st, ["velocity_probe.csv", "velocity_probe_random.csv", "velocity_stepped_probe_r2.csv",
                     "velocity_stepped_probe_random_r2.csv"])


def page_paper_renderer(st):
    _head(st, "The paper's renderer and layer numbering",
          "Does the paper's own renderer (Kubric), its layer numbering, or its probe reproduce its direction curve?",
          "The velocity videos were re-rendered with Kubric following the paper's appendix, and probed with "
          "ridge and with the paper's AdamW sweep, with layer 0 as the first block's output or as the patch "
          "embedding.")
    target = st.radio("Variable", ["direction_deg", "speed"], horizontal=True,
                      format_func={"direction_deg": "direction", "speed": "speed"}.get, key="pr_t")
    st.plotly_chart(fig_paper_renderer(target=target), width="stretch")
    _answer(st, "The renderer changes nothing (0.85 against 0.83 at layer 0). No combination reproduces the "
                "paper's low layers 1–7 on ordinary videos. Kubric videos with the ball held still inside each "
                "token come closest: within about 0.13 per layer of the paper's direction curve.",
            "Paper values read off its Fig. 2c by eye. Unstated settings of the paper (probe training, frame "
            "handling) are open questions for the authors.")
    _data_links(st, ["kubric_direction_speed_layers0-8.csv"])


def page_magnitudes(st):
    _head(st, "Speed and acceleration come early",
          "Are magnitudes (speed, acceleration) available before direction, as the paper reports?",
          "Probes on balls that accelerate from rest, and direction at layer 0 split by speed.")
    st.plotly_chart(fig_magnitudes(), width="stretch")
    _answer(st, "Acceleration size is readable from layer 0, as in the paper. About one pixel of movement per "
                "frame is enough to read direction at layer 0.",
            "Each speed has only 56 videos, so single bars are noisy.")
    _data_links(st, ["acceleration_probe.csv", "velocity_direction_L0_by_speed.csv"])


def page_learned(st):
    _head(st, "Learned, or built in?",
          "Does the direction signal at layer 8, and the possible/impossible signal, also appear in an "
          "untrained network?",
          "The same videos through V-JEPA 2-L with random weights, probed the same way.")
    st.plotly_chart(fig_learned(), width="stretch")
    _answer(st, "Both are learned. With random weights, direction on stepped videos stays at about 0.2 at "
                "every layer (0.92 at layer 8 when trained), and IntPhys stays at chance (0.50).")
    _data_links(st, ["random_weights_kubric_intphys.csv", "intphys_probe_paired.csv"])


def page_rotation(st):
    _head(st, "Rotated videos",
          "Is the direction code general, or tied to how the training videos looked?",
          "A probe is fitted on the original Kubric videos and tested on rotated copies it has never seen. "
          "90° keeps straight motion straight on the 16 × 16 patch grid; 45° makes it diagonal; 22.5° moves "
          "every video to an angle never trained on. Every rotation also turns the lighting.")
    c1, c2 = st.columns(2)
    videos = c1.radio("Videos", ["kubric ordinary", "kubric stepped"], horizontal=True,
                      format_func=lambda v: v.split()[1])
    metric = c2.radio("Measure", ["r2", "err"], horizontal=True,
                      format_func={"r2": "R²", "err": "angular error"}.get)
    st.plotly_chart(fig_rotation(videos=videos, metric=metric), width="stretch")
    _answer(st, "On ordinary videos: at layers 0–2 even a 90° rotation breaks the code, so it is tied to the "
                "image itself (22.5° does transfer there, but with about the error that snapping to the nearest "
                "trained angle would give). At layers 3–7 it survives 90° but not 45°, so it is tied to the patch "
                "grid. From layer 8 it survives every rotation and reads angles it was never trained on. On stepped "
                "videos a general code appears only around layers 13–16.",
            "Single linear probes; values swing from layer to layer, so stage boundaries are approximate.")
    _data_links(st, ["rotation_transfer.csv"])


def page_temporal_order(st):
    _head(st, "Detecting shuffled frames",
          "Where does the model start to care about the order of events?",
          "Probes tell intact videos from shuffled ones: frames shuffled inside tokens, or whole tokens "
          "shuffled; and the same after removing local attention at layers 5–6.")
    st.plotly_chart(fig_temporal_order(), width="stretch")
    _answer(st, "Shuffling inside tokens is visible from layer 0. Shuffling whole tokens rises from chance to "
                "0.96 between layers 5 and 6; removing local attention there delays it.")
    _data_links(st, ["shuffled_frames_probe.csv", "shuffled_pairs_probe.csv", "ablate_shuffle_L5-6_combined.csv"])


def page_attention(st):
    a = _csv(RESULTS, "attention_distance.csv")
    lo = int(a.loc[a.spatial_min_head.idxmin(), "layer"])
    _head(st, "Local attention heads",
          "Do unusually local attention heads appear in the middle of the network, as the paper reports?",
          "Mean attention distance of every head, in space (patches) and time (tubelets), per layer.")
    st.plotly_chart(fig_attention(), width="stretch")
    _answer(st, f"The most local head in space is at layer {lo}; the shaded band shows the spread across heads.")
    _data_links(st, ["attention_distance.csv"])


def page_ablations(st):
    _head(st, "Removing local attention",
          "Does removing local attention in the early-middle layers destroy direction, as the paper reports?",
          "Attention to nearby tokens is masked at the named layers; direction and speed are then read at "
          "layer 10.")
    st.plotly_chart(fig_ablations(), width="stretch")
    _answer(st, "Only one condition matters: on stepped videos, removing local attention at layers 4–6 lowers "
                "direction from 0.94 to 0.58 while speed is unchanged. On ordinary videos nothing tested changes "
                "direction. The paper's drop (0.97 to 0.14) is not reproduced.")
    _data_links(st, ["ablation_summary_L10.csv", "ablation_readouts.csv"])


def page_dimensions(st):
    _head(st, "How many dimensions direction uses",
          "How many dimensions hold direction, counted the paper's way?",
          "Probes are trained, projected out and retrained until the variable can no longer be read.")
    st.plotly_chart(fig_dimensions(), width="stretch")
    _answer(st, "The count depends on the method: 64–92 dimensions on ordinary videos and 2–48 on stepped "
                "ones with the paper's method, yet removing just the two most informative directions erases "
                "the linear signal at every layer tested.")
    _data_links(st, ["velocity_dimension_by_layer.csv", "velocity_stepped_dimension.csv"])


def page_ring(st):
    _head(st, "Shape of the direction code",
          "Is direction arranged as a ring, as the paper describes?",
          "Stepped videos with 24 directions; at every layer, how reliably directions are arranged and how much "
          "of that arrangement is a ring (first harmonic) or treats opposite directions alike (second).")
    st.plotly_chart(fig_ring(), width="stretch")
    _answer(st, "No reproducible structure at layers 0–2; an ordered ring by layer 11; from layer 12 on, a "
                "growing share where opposite directions look alike.")
    _data_links(st, ["stepped24_manifold_direction.csv"])


def page_intphys(st):
    _head(st, "Possible vs impossible (IntPhys)",
          "Where can the model tell physically possible videos from impossible ones?",
          "Probes on the IntPhys dev set, scored one video at a time, or by comparing each impossible video with "
          "the possible ones from its own scene.")
    st.plotly_chart(fig_intphys(), width="stretch")
    _answer(st, "Scored in pairs, accuracy rises from 0.54 to about 0.8 by layers 5–8 and 0.91 by layers 11–12, "
                "close to the paper. One video at a time it stays below 0.7. With random weights it is at chance.",
            "The paper does not state how it scores accuracy; the match depends on paired scoring.")
    _data_links(st, ["intphys_probe_paired.csv", "random_weights_kubric_intphys.csv"])


def page_steering_probe(st):
    _head(st, "Steering, measured the paper's way",
          "Can the representation be pushed so that a direction probe reads a chosen direction?",
          "The paper's method: replace each video's position in the span of many probes with the position for "
          "the target direction, and read it back with a separate probe at the same layer.")
    stim = st.radio("Videos", ["velocity", "velocity_stepped"], horizontal=True,
                    format_func={"velocity": "ordinary (layer 8)", "velocity_stepped": "stepped (layer 10)"}.get)
    st.plotly_chart(fig_steering_probe(stimuli=stim), width="stretch")
    _answer(st, "Yes at the steered layer: with enough probes the probe reads the target within a few degrees, "
                "as the paper reports. Read a few layers later, the effect has faded.")
    _data_links(st, ["steering_curves.csv", "velocity_steering_propagation_L8.csv"])


def page_steering_predictor(st):
    _head(st, "Does the model use direction?",
          "If direction is steered, does the model then predict the ball moving in the new direction?",
          "Each edit is passed through the rest of the encoder and V-JEPA 2's predictor. The predicted future "
          "is compared with the real future of a matched video moving in the target direction, against "
          "same-size random, permuted and shuffled-label edits. A run passes only if all three tests pass.")
    st.plotly_chart(fig_steering_predictor(), width="stretch")
    _answer(st, "Not reliably. The paper's steer changes the probe but not the prediction. A ring-shaped steer "
                "at layer 8 passes in some runs and fails in others. On stepped videos nothing steers direction.",
            "Green: passes all three tests. The one green stepped row passes the rule, but the direction read "
            "from its predictions does not change and no more of them move towards the target, so it is not "
            "counted as steering. Samples A and B are two draws of 32 and 48 videos; the sample-A rows share "
            "their videos. The rule was tightened twice after seeing data, as FINDINGS explains.")
    st.dataframe(steering_table(), hide_index=True, width="stretch")
    _data_links(st, ["steering_through_predictor.csv"])


PAGES = [
    ("token-motion", "Motion inside a token", page_token_motion),
    ("paper-renderer", "Paper's renderer and numbering", page_paper_renderer),
    ("magnitudes", "Speed and acceleration", page_magnitudes),
    ("learned", "Learned or built in?", page_learned),
    ("rotation", "Rotated videos", page_rotation),
    ("temporal-order", "Shuffled frames", page_temporal_order),
    ("local-heads", "Local attention heads", page_attention),
    ("ablations", "Removing local attention", page_ablations),
    ("dimensions", "Dimensions", page_dimensions),
    ("ring", "Shape of the code", page_ring),
    ("intphys", "IntPhys", page_intphys),
    ("steering-probe", "Steering, the paper's way", page_steering_probe),
    ("steering-predictor", "Does the model use direction?", page_steering_predictor),
]

FIGURES = [fig_token_motion, fig_paper_renderer, fig_magnitudes, fig_learned, fig_rotation,
           fig_temporal_order, fig_attention, fig_ablations, fig_dimensions, fig_ring, fig_intphys,
           fig_steering_probe, fig_steering_predictor]
