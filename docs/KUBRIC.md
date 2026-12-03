# Kubric stimuli

The paper renders its ball datasets with Kubric (Blender 2.93, PyBullet). `scripts/kubric_ball.py`
rebuilds them from the description in its Appendix A.1.2. Everything the paper states is
reproduced; everything it does not state is chosen, listed in the script's header, and written
with each render to `kubric_settings.json`. Those choices (camera intrinsics, colours, light,
render samples) are the main remaining uncertainty and are worth confirming with the authors.

Differences from this repository's own renderer (`physprobe/stimuli.py`): a perspective camera
instead of an orthographic one, Blender shading and lighting, and start positions drawn
separately for each (direction, magnitude) pair instead of 7 positions shared by all videos.

## Run

Needs Docker. Rendering is on the CPU; expect tens of seconds per video (check with one first).

```bash
# one video, to check that rendering works and to time it
docker run --rm --user $(id -u):$(id -g) -v "$(pwd):/kubric" -w /kubric kubricdockerhub/kubruntu \
  /usr/bin/python3 scripts/kubric_ball.py --set velocity --out kubric_out/test --stop 1

# all three sets (velocity, velocity with the ball held within each tubelet, acceleration);
# the second argument is the number of parallel renders
bash scripts/kubric_render.sh kubric_out 2

# import into physprobe datasets
bash scripts/kubric_import.sh kubric_out data
```

Then extract and probe as for any dataset, for example with the paper's probe sweep:

```bash
python -m physprobe extract --data data/kubric_velocity --out runs/vjepa2-l/kubric_velocity/acts
python -m physprobe probe --acts runs/vjepa2-l/kubric_velocity/acts --out runs/vjepa2-l/kubric_velocity/probe --solver adamw
python -m physprobe pez --probe runs/vjepa2-l/kubric_velocity/probe
```

## The emergence test

`physprobe pez` applies the paper's formal criterion (App. D.2): a sigmoid fit to the layer
curve with fit R² > 0.9, inflection at ≤ 50% of depth, and a peak ≥ 15 points above chance
(accuracy) or R² ≥ 0.1. As written, the criterion is also met by a curve that is high from
layer 0 (its fitted inflection then lies before layer 0): this repository's ordinary-video
direction curve passes it with layer 0 at 0.83. The command therefore also prints the value at
layer 0, the rise to the peak, and the inflection layer.
