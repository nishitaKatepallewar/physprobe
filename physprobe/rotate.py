"""Rotation tests for the direction code (a question raised in review of this work).

`rotate_folder` writes a copy of a frame-folder dataset with every frame rotated by `deg`
(counter-clockwise as displayed, about the image centre, no resizing; the corners left
uncovered are filled with the frame's median border colour). Direction labels become
(direction + deg) mod 360 and x/y component pairs are rotated with them, so a probe that
reads direction from what the ball does should give the new labels.

Two uses:
  - deg = 45 keeps the set of directions (multiples of 45) but turns straight motion into
    diagonal motion on the 16 x 16 patch grid, and vice versa: a code tied to the pixel
    grid would fail here;
  - deg = 22.5 moves every video to a direction never seen in training: a smooth, ring-like
    code should read the in-between angles, a code of 8 separate classes would not.

`transfer` fits a probe on one activation cache and tests it on another, per layer, and
also reports the mean signed angular error (a code that ignores the rotation would show a
bias of about -deg).

Caveat: rotating the frame also rotates the lighting and shadows; a probe that used the
shadow's direction relative to the ball would be affected in the same way as one that used
the motion.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .datasets import IMG_EXT, VideoDataset, write_folder

PAIRS = [("vx", "vy"), ("ax", "ay"), ("vx_pxf", "vy_pxf"), ("ax_pxf2", "ay_pxf2")]


def _rotate_image(path: Path, deg: float):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    a = np.asarray(im)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    fill = tuple(int(v) for v in np.median(border, 0))
    return im.rotate(deg, resample=Image.BICUBIC, expand=False, fillcolor=fill)


def rotate_labels(labels: pd.DataFrame, deg: float, angle_col: str = "direction_deg") -> pd.DataFrame:
    out = labels.copy()
    if angle_col in out:
        out[angle_col] = (out[angle_col].astype(float) + deg) % 360
    c, s = np.cos(np.deg2rad(deg)), np.sin(np.deg2rad(deg))
    for x, y in PAIRS:
        if x in out and y in out:
            vx, vy = out[x].astype(float).to_numpy(), out[y].astype(float).to_numpy()
            out[x], out[y] = c * vx - s * vy, s * vx + c * vy
    out["rotated_deg"] = deg
    return out


def rotate_folder(src: str | Path, out: str | Path, deg: float, angle_col: str = "direction_deg",
                  progress: bool = True) -> VideoDataset:
    ds = VideoDataset(src)
    if ds.kind != "folder":
        raise ValueError("rotate_folder needs a frame-folder dataset (make-folder)")
    out = Path(out)
    lab = ds.labels.copy()
    paths = []
    it = range(len(lab))
    if progress:
        from tqdm import tqdm
        it = tqdm(it, desc=f"rotate {deg:g} deg")
    for i in it:
        p = Path(lab.iloc[i]["path"])
        if not p.is_absolute():
            p = ds.root / p
        if not p.is_dir():
            raise ValueError(f"{p}: rotate_folder handles frame folders only")
        dst = out / "videos" / f"{i:04d}"
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(f for f in p.iterdir() if f.suffix.lower() in IMG_EXT):
            _rotate_image(f, deg).save(dst / (f.stem + ".png"))
        paths.append(str(dst.resolve()))
    lab = rotate_labels(lab, deg, angle_col)
    lab["path"] = paths
    lab = lab.drop(columns=[c for c in ("video_id",) if c in lab])
    m = ds.meta
    return write_folder(out, lab, m.get("targets", {}), m.get("group"), m.get("frames", 16),
                        m.get("sampling", "uniform"), m.get("stride", 1),
                        extra={"rotated_from": str(Path(src).resolve()), "rotated_deg": deg})


def transfer(train_cache, test_cache, target: str, kind: str, layers=None, **fit_kw) -> pd.DataFrame:
    """Fit on all of train_cache, test on all of test_cache, per layer."""
    from .probes import fit_predict, make_target, resolve_groups, score
    A, B = train_cache, test_cache
    lab = pd.concat([A.labels, B.labels], ignore_index=True)
    t = make_target(lab, target, kind)
    nA = len(A.labels)
    tr, te = np.arange(nA), np.arange(nA, len(lab))
    groups = resolve_groups(A.labels, A.group)
    rows = []
    for l in (range(A.n_layers) if layers is None else layers):
        X = np.concatenate([A.layer(l), B.layer(l)]).astype(np.float64)
        pred, info, _ = fit_predict(X[tr], t, tr, X[te], groups, **fit_kw)
        r = {"layer": l, "target": target, **score(t, te, pred)}
        if kind == "circular":
            ang = np.rad2deg(np.arctan2(pred[:, 0], pred[:, 1]))
            d = (ang - t.angle[te] + 180) % 360 - 180
            r["mean_signed_err_deg"] = float(np.rad2deg(np.angle(np.exp(1j * np.deg2rad(d)).mean())))
        rows.append(r)
    return pd.DataFrame(rows)
