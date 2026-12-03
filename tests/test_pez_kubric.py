import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

from physprobe import pez
from physprobe.cli import main


def test_pez_sigmoid_curve_passes_and_flat_fails():
    L = np.arange(24)
    rising = 0.1 + 0.85 / (1 + np.exp(-(L - 7) * 1.5))
    r = pez.criterion(L, rising, "r2")
    assert r["pez"] and 0.2 < r["inflection_frac"] < 0.4 and r["rise"] > 0.7
    flat = np.full(24, 0.9) + np.random.default_rng(0).normal(0, 0.01, 24)
    assert not pez.criterion(L, flat, "r2")["c1_fit"]
    acc = 0.5 + 0.03 / (1 + np.exp(-(L - 7)))  # rises, but only 3 points above chance
    assert not pez.criterion(L, acc, "accuracy")["c3_magnitude"]


def test_pez_command(tmp_path):
    L = np.arange(24)
    df = pd.DataFrame({"target": "direction_deg", "kind": "circular", "layer": L,
                       "r2_mean": 0.1 + 0.85 / (1 + np.exp(-(L - 7) * 1.5))})
    df.to_csv(tmp_path / "probe_summary.csv", index=False)
    main(["pez", "--probe", str(tmp_path), "--out", str(tmp_path / "pez.csv")])
    assert pd.read_csv(tmp_path / "pez.csv").pez.iloc[0]


def _kubric_script():
    spec = importlib.util.spec_from_file_location(
        "kubric_ball", Path(__file__).resolve().parents[1] / "scripts" / "kubric_ball.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_kubric_design_matches_the_paper():
    k = _kubric_script()
    v, a = k.design("velocity", 0), k.design("acceleration", 0)
    assert len(v) == 392 and len(a) == 280
    xy = np.array([[r["start_x"], r["start_y"]] for r in v])
    assert np.abs(xy).max() <= 2.0
    # starts are drawn separately for each (direction, speed) pair
    pairs = pd.DataFrame(v).groupby("pair_id")[["start_x"]].first()
    assert pairs.start_x.nunique() == len(pairs) == 56
    # constant velocity, and the stepped variant holds position within each tubelet
    p = k.positions(v[10], "velocity", "ordinary")
    d = np.diff(p, axis=0)
    assert np.allclose(d, d[0]) and np.allclose(np.linalg.norm(d[0]) * 24, v[10]["speed"])
    s = k.positions(v[10], "velocity", "stepped")
    assert np.allclose(s[0], s[1]) and np.allclose(s[2], p[2]) and not np.allclose(s[1], s[2])
    # constant acceleration from rest
    q = k.positions(a[5], "acceleration", "ordinary")
    dd = np.diff(q, 2, axis=0)
    assert np.allclose(dd, dd[0]) and np.allclose(np.linalg.norm(dd[0]) * 24 ** 2, a[5]["accel"])


def test_kubric_design_only_writes_a_manifest(tmp_path):
    k = _kubric_script()
    import sys
    argv = sys.argv
    try:
        sys.argv = ["kubric_ball.py", "--set", "velocity", "--out", str(tmp_path), "--design-only"]
        k.main()
    finally:
        sys.argv = argv
    m = pd.read_csv(tmp_path / "manifest.csv")
    assert len(m) == 392 and {"path", "direction_deg", "speed", "speed_pxf", "start_id"} <= set(m.columns)
    assert (tmp_path / "kubric_settings.json").exists()


def test_extract_paper_indexing_shifts_layers_by_one(tmp_path):
    main(["make", "velocity", "--out", str(tmp_path / "data"), "--grid", "direction_deg=0,90",
          "speed=2", "--n-starts", "2"])
    common = ["--random-init", "--tiny", "--res", "64", "--device", "cpu"]
    main(["extract", "--data", str(tmp_path / "data"), "--out", str(tmp_path / "b")] + common)
    main(["extract", "--data", str(tmp_path / "data"), "--out", str(tmp_path / "p"), "--indexing", "paper"] + common)
    b, p = np.load(tmp_path / "b" / "pooled.npy"), np.load(tmp_path / "p" / "pooled.npy")
    e = np.load(tmp_path / "b" / "embed.npy")
    assert b.shape == p.shape
    np.testing.assert_allclose(p[:, 0], e, rtol=1e-5, atol=1e-6)        # paper layer 0 = embedding
    np.testing.assert_allclose(p[:, 1:], b[:, :-1], rtol=1e-5, atol=1e-6)  # paper layer i = block i-1


def test_probe_without_standardizing_runs_and_differs():
    from physprobe.probes import Target, fit_predict
    rng = np.random.default_rng(0)
    n, d = 120, 16
    X = rng.normal(size=(n, d))
    X[:, 0] *= 1000.0  # one huge-valued dimension, as in early layers
    ang = rng.uniform(0, 360, n)
    th = np.deg2rad(ang)
    X[:, 1:3] += np.c_[np.sin(th), np.cos(th)]
    t = Target("direction_deg", "circular", np.c_[np.sin(th), np.cos(th)], ang)
    tr, te = np.arange(90), np.arange(90, n)
    g = np.arange(90) % 5
    a, _, _ = fit_predict(X[tr], t, tr, X[te], g, solver="adamw", epochs=20)
    b, _, _ = fit_predict(X[tr], t, tr, X[te], g, solver="adamw", epochs=20, standardize=False)
    assert a.shape == b.shape and not np.allclose(a, b)


def test_motion_blur_smears_the_ball_along_its_path():
    from physprobe import stimuli
    row = {"direction_deg": 0, "speed": 6, "start_x": 0.0, "start_y": 0.0}
    still = stimuli.render_row("velocity", row, 4, 128, "plain").astype(float)
    blur = stimuli.render_row("velocity", row, 4, 128, "plain", blur=1.0).astype(float)
    bg = still[1, 0, 0]
    on = lambda im: (np.abs(im - bg).sum(-1) > 20)
    a, b = on(still[1]), on(blur[1])
    ws = a.any(0).sum()
    wb = b.any(0).sum()
    hs, hb = a.any(1).sum(), b.any(1).sum()
    assert wb > ws and abs(hb - hs) <= 1   # longer along x (the motion), same height


def test_rotate_labels_and_frames(tmp_path):
    from PIL import Image
    from physprobe import rotate, stimuli
    from physprobe.datasets import VideoDataset, write_folder
    rows = []
    for i, d in enumerate([0, 90]):
        v = stimuli.render_row("velocity", {"direction_deg": d, "speed": 4, "start_x": 0.0, "start_y": 0.0},
                               4, 64, "plain")
        f = tmp_path / "src" / f"v{i}"
        f.mkdir(parents=True)
        for t, im in enumerate(v):
            Image.fromarray(im).save(f / f"rgba_{t:05d}.png")
        rows.append({"path": str(f), "direction_deg": d, "vx": float(np.cos(np.deg2rad(d))),
                     "vy": float(np.sin(np.deg2rad(d))), "start_id": i})
    write_folder(tmp_path / "src_ds", pd.DataFrame(rows), {"direction_deg": "circular"}, "start_id", frames=4)
    out = rotate.rotate_folder(tmp_path / "src_ds", tmp_path / "rot", 90, progress=False)
    lab = VideoDataset(tmp_path / "rot").labels
    assert list(lab.direction_deg) == [90.0, 180.0]
    np.testing.assert_allclose(lab[["vx", "vy"]].to_numpy(), [[0, 1], [-1, 0]], atol=1e-9)
    # the ball moving right (0 deg) now moves up the image after a 90 deg rotation
    fr = [np.asarray(Image.open(p)).astype(float) for p in sorted(Path(lab.path[0]).glob("*.png"))]
    bg = fr[0][1, 1]
    ys = [np.mean(np.where(np.abs(f - bg).sum(-1) > 30)[0]) for f in (fr[0], fr[-1])]
    assert ys[1] < ys[0]
    assert len(out) == 2


def test_probe_transfer_command(tmp_path):
    main(["make", "velocity", "--out", str(tmp_path / "data"), "--grid", "direction_deg=0,90,180,270",
          "speed=2,4", "--n-starts", "2"])
    main(["extract", "--data", str(tmp_path / "data"), "--out", str(tmp_path / "acts"), "--random-init",
          "--tiny", "--res", "64", "--device", "cpu"])
    main(["probe-transfer", "--train", str(tmp_path / "acts"), "--test", str(tmp_path / "acts"),
          "--target", "direction_deg:circular", "--solver", "ridge", "--layers", "0,1",
          "--out", str(tmp_path / "t.csv")])
    df = pd.read_csv(tmp_path / "t.csv")
    assert list(df.layer) == [0, 1] and {"r2", "circ_mae_deg", "mean_signed_err_deg"} <= set(df.columns)
