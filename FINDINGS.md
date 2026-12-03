# Findings: physical variables in V-JEPA 2-L

An independent, partial replication of Joseph et al. (2026), *Interpreting Physics in Video World
Models* ([arXiv:2602.07050](https://arxiv.org/abs/2602.07050); published at ICML 2026,
[PMLR 306](https://proceedings.mlr.press/v306/joseph26a.html)), with additional control
experiments. The code and stimuli are this repository's own, not the original authors'.
Model: V-JEPA 2 ViT-L (`facebook/vjepa2-vitl-fpc64-256`), 16 frames at 224 × 224.
Numbers: [`docs/results/`](docs/results/README.md). Figures: `python docs/make_figures.py`.

**Status: preliminary.** Single runs on one model size, with this repository's own renderer and
code, not independently reviewed. Where results differ from the paper, the most likely
explanations are differences in setup (stimuli, preprocessing, unspecified settings) or errors
here, not errors in the paper.

## Summary

1. **On ordinary moving-ball videos, motion direction is linearly decodable from the first layer**
   (R² 0.83), and nearly as well from a randomly initialised network (R² 0.81–0.86). V-JEPA 2
   encodes each pair of frames as one token (tubelet size 2), so motion is visible inside single
   tokens. With these stimuli the paper's emergence of direction at about one-third depth
   is not observed; pretraining instead raises decoding from about 0.8 to 0.99. The early signal
   is present at every speed tested, down to about one pixel of movement per frame, and at the
   checkpoint's native 256 × 256 input (R² 0.87 at layer 0). Why the paper's videos behave
   differently is not established here (see Limitations).
2. **When motion is removed from inside tokens** (the ball is static within each frame pair and
   moves between pairs), **a pattern like the paper's appears**: direction is at R² ≈ 0 at layers
   0–3 and reaches 0.91 at layer 8 (not monotonically: 0.32 at layer 4, 0.17 at layer 5), speed
   is decodable earlier (0.86 by layer 2), and a randomly initialised network decodes neither.
   Stepped videos never occur in natural footage, so this is a diagnostic, not natural motion.
3. **On stepped videos, removing local attention at layers 4–6 reduces direction decoding.**
   Direction R² at layer 10 falls from 0.94 to 0.58 while speed is unchanged (0.96 → 0.97); later
   layers recover part of it. The same ablation at the paper's layers (7–8) gives 0.89–0.94. On
   ordinary videos no ablation tested changes direction. The paper reports 0.97 → 0.14 for its
   combined condition; no condition here comes close to a drop of that size.
4. **Shuffle detection rises sharply between layers 5 and 6.** Telling intact videos from videos
   with shuffled frame pairs rises gradually from chance (0.50) at layer 0 to 0.75 at layer 5,
   then to 0.96 at layer 6. Removing local attention at layers 5–6 delays it (0.78 at
   layer 6, 0.82 at layer 8), with recovery by layer 10–11. The most local attention heads are at
   similar layers.
5. **Dimension counts depend on the method.** Removing the two directions most correlated with
   (sin θ, cos θ), estimated on training videos, leaves held-out R² = 0.00 at every layer tested,
   on both stimulus sets. This is close to guaranteed for any variable that is linearly decodable,
   so it shows that two directions suffice to *erase* the linear signal, not that the model stores
   direction in two dimensions. The paper's orthogonal-probe count gives 64–92 (ordinary) and
   2–48 (stepped) dimensions. In steering, a 2-dimensional difference-of-means shift steers poorly
   on stepped videos (36° error) while 10 orthogonal probes (20 dimensions) reach 6°.
6. **Steering inside the running network fades.** A steer added to every token at layer 8
   (ordinary videos) is read as the target by layer 8's probe (3–5° error) but no longer by
   layer 11's (79°). Why is not established: on ordinary videos the true motion is still present
   in every token, so later layers may recompute it, and a single shift added to all tokens is a
   crude edit.
7. **Shape of the direction code (stepped videos, 24 directions):** no reproducible structure at
   layers 0–2; an ordered ring by layer 11 (ring order 0.99); from layer 12 on, a growing second
   harmonic (opposite directions represented alike, up to 55% of the variance by layer 23). A
   weak four-fold pattern at layers 3–4 appears in one computation of the statistics but not in
   another (see Results 5), so it is not treated as a finding.
8. **On the IntPhys dev set, the paper's possible-vs-impossible emergence appears when each
   impossible video is compared with the possible videos of its own scene** (paired scoring,
   with the paper's 20-configuration probe sweep): 0.54 at layer 0, 0.74–0.85 at layers 5–8,
   0.91 at layers 11–12, 0.88 at layer 23. Judged one video at a time, the same probes reach
   0.58 at layer 8 and 0.68 at best. The paper does not state how its accuracy is scored, so the
   match depends on that inference. The decline toward the output that the paper reports is not
   seen.
9. **Steering direction makes direction probes read the target, but has not been shown to make
   the model predict motion in the target direction.** Here an edit is passed through the rest
   of the encoder and through V-JEPA 2's predictor, and the predicted future is compared with
   the real future of a matched video moving in the target direction. With the paper's subspace
   steer at layer 8 (20 or 35 probes), a probe at layer 8 reads the target (110° → 5° error), but
   the predicted future does not move towards the target video's future (ordinary videos,
   approach z = −1.2; shift 2–3% of the activation norm). Pushes 4 and 16 times larger do not
   pass the decision rule either. A ring-shaped steer at layer 8 passes on one sample of 32
   videos at 90° (at 10%, 20% and 40% of the activation norm) and on a second sample of 48 videos
   at 0°, but fails on that second sample at 90° and 225°; at layers 4, 6, 10 and 12 it fails.
   On stepped videos one condition passes (the paper's steer pushed 16 times harder), but the
   direction read from the predictions does not change and no more predictions move towards the
   target video's future than without steering, so it is not counted as steering direction.
   Readouts of the predicted future can mislead: on stepped videos
   at layer 14 a linear reader read the steered predictions as 32° from the target while the
   predictions moved away from the target video's future. See Results 7.
10. **Learned, and general only from about layer 8.** With random weights, direction on Kubric
   stepped videos stays at R² 0.20–0.22 at every layer (0.92 at layer 8 when trained), and
   IntPhys paired accuracy stays at 0.50. On ordinary Kubric videos, a probe fitted on the
   original videos reads direction from the same videos rotated by 90° from layer 3 on (mean R²
   0.80 at layers 3–7, 0.95 at layers 8–17), but from videos rotated by 45° only from layer 8 on
   (0.13 at layers 3–7, 0.79 at layers 8–17); neither rotation transfers at layers 0–2. A
   rotation of 45° turns straight motion into diagonal motion on the 16 × 16 patch grid, and
   both rotations turn the lighting. One reading: the direction code is tied to the image at
   layers 0–2, to the orientation of the patch grid at layers 3–7, and general from about layer
   8, where angles between the trained ones (22.5° off) are also read (mean R² 0.85 at layers
   8–17). See Results 8.

All results come from single runs (one seed, one cross-validation split per fold).

## Scope and comparison with the paper

| Claim in the paper | Result here | Status |
|---|---|---|
| Speed and acceleration magnitude are decodable from early layers | speed R² 0.98 (ordinary), 0.86 by layer 2 (stepped); acceleration 0.97 at layer 0 | reproduced |
| Direction emerges at about one-third depth | not on ordinary videos (0.83 at layer 0); yes on stepped videos (0.00 → 0.91 by layer 8) | not reproduced on ordinary videos; a similar pattern only without within-token motion |
| Shuffled-video detection shows a similar emergence | single-frame shuffling: 0.96 at layer 0; tubelet-pair shuffling: 0.50 → 0.96 at layer 6 | reproduced with tubelet-pair shuffling |
| Local heads appear at the transition | most local heads at layers 4–10; minimum mean spatial distance at layers 5–6 | reproduced |
| Direction-tuned MLP units tile 360°, absent in early layers and emerging at the transition | 360° coverage at every layer, including layer 0; tuning strength rises at layers 4–5 (ordinary videos) | partly: tiling present, but not absent early (consistent with direction being available at layer 0 on these videos) |
| Combined local-attention ablation removes direction (0.97 → 0.14) | largest drop 0.94 → 0.58, at layers 4–6 on stepped videos; no effect on ordinary videos | partly: an effect on stepped videos, much smaller, earlier |
| Direction needs many orthogonal probe dimensions | 18–92 by that method; erasing 2 directions removes linear decodability | method-dependent |
| One probe cannot steer direction; ~20 can (82.9° → 11.9°) | 1 probe: 82–86°; 10–20 probes: 4–6° | reproduced |
| Direction and violation-of-expectation subspaces are near-orthogonal (69–75°) | IntPhys: 73–74° against 75–76° for random subspaces of the same sizes; `permanence`: 63–75° against 73–76° | not distinguishable from random subspaces; the IntPhys probe inside this analysis scores only 0.53–0.56 |
| IntPhys possible vs impossible: chance early, about 85–95% at about one-third depth | paired: 0.54 at layer 0, 0.82 at layer 8, 0.91 at layers 11–12; per video: 0.52, 0.58, 0.65 | reproduced with paired scoring; not per video. The paper's scoring is not stated |
| Steering ~20 probes at layer 8 controls direction (evaluated by a probe at layer 8) | same at layer 8 (110° → 5°); passed through the predictor, the predicted future does not move towards the target direction | readout reproduced; an effect on the model's predictions not found |
| ... peaking mid-network and declining toward the output | paired: 0.85–0.91 from layer 10 to 23 | decline not reproduced |

Not tested: V-JEPA 2-H and -g, VideoMAE-v2, the CLEVRER / ImageNet / Something-Something-v2
controls, attentive probes on IntPhys, and the paper's predictor-based violation-of-expectation
analysis. (The predictor is used here only for the steering test in Results 7.)

## Methods in brief

- **Stimuli** (`physprobe/stimuli.py`): top-down orthographic renders of a ball of radius 0.3 m
  on an 8 × 8 m textured floor, 16 frames at 24 fps, flat shading with a contact shadow. The
  paper renders with Kubric/Blender and a perspective camera; trajectories match its
  description, pixels do not.
  - `velocity`: 8 directions × 7 speeds (1–7 m/s) × 7 start positions = 392 videos.
  - `velocity_centered`: as above, but each trajectory passes through its position at mid-clip.
  - `velocity_stepped`: as `velocity_centered`, with the ball static for the two frames of each
    tubelet and moving between tubelets. Also run with 24 directions × 3 speeds × 5 positions.
  - `shuffled_pairs`: each `velocity` video intact and with its 8 tubelets in random order.
  - `permanence`: a ball passes behind a panel and continues, vanishes, jumps sideways or grows
    (matched pairs; 240 videos). A stand-in for IntPhys.
  - IntPhys dev set (Riochet et al.): 3 blocks × 30 scenes × 4 videos (2 possible, 2 impossible)
    = 360 videos, 16 frames spread uniformly over each ~100-frame clip.
- **Activations**: residual stream after each of the 24 blocks, mean-pooled over 1568 tokens.
- **Probes**: linear, grouped 5-fold cross-validation (groups: start position or matched scene);
  directions regressed as (sin θ, cos θ). Ridge (penalty chosen on a grouped validation split) or
  the paper's 20-configuration AdamW sweep; the table README lists which run used which.
  For matched possible/impossible sets, `probe --paired scene` also reports paired accuracy:
  within each scene, the share of (possible, impossible) pairs in which the possible video gets
  the higher probe score, using probes that never saw that scene.
- **Ablations**: attention logits from each query to keys within the given spatial (patches) or
  temporal (tubelets) distance are masked before the softmax at the stated layers, all heads.
  "Combined s = 3, t = 1" removes keys within 3 patches *or* within 1 tubelet; under *and* it
  would remove a subset of what "spatial s = 7" removes, inconsistent with the paper's finding that
  combined is the most damaging. Runs with *and* are reported for comparison.
- **Subspaces and steering**: orthogonal probe sequences and stop thresholds as in the paper;
  erasure removes the rank-*k* cross-covariance between activations and target (k = 2 for an
  angle). Steering follows the paper's 70/30 protocol with an evaluation probe that never sees
  the activations it scores ("strict"). The difference-of-means control shifts each activation by
  (target-condition mean − own-condition mean), restricted to the top 2 or all 7 principal axes of
  the condition means.
- **Steering through the predictor** (`physprobe disturb`, following the logic of Thorat et al.,
  [arXiv:2111.07898](https://arxiv.org/abs/2111.07898)): the encoder sees all 8 tubelets, an edit
  is added to every token at one layer, and the predictor predicts tubelets 5–8 from 1–4. Edits:
  the paper's subspace steer (probe sequence fitted on videos that are not steered), a ring steer
  (moves each video's angle on a least-squares ring of two harmonics, keeping its residual), or a
  difference of condition means. Controls of the same norm per video: the steer's elements
  permuted, a random direction, and (ring and mean only) the same steer built from shuffled
  labels. Measures, against layer-normalised encoder outputs: error to the video's own future;
  error to the future of the matched video (same speed and start, target direction); and the
  direction read from the predicted future by leave-one-video-out linear and nearest-neighbour
  readers. Decision rule: the reader works (held-out error ≤ 45°); the steer brings the
  prediction closer to the target video's future than no steering does ("approach", z ≤ −2);
  closer to it relative to the video's own future, so the gap between the two errors shrinks
  ("gap", z ≤ −2); and closer to it than every control does ("pull", z ≥ 2). The rule was
  changed twice after results were seen: it began as pull alone, which counts a steer that only
  damages the prediction less than the controls; approach was added, which counts an edit that
  improves the prediction towards every future alike; then gap. 32–48 steered videos per run,
  target 90° unless stated.
- **Shapes**: condition means per value; split-half reliability across start positions;
  noise-corrected harmonic content and dimensionality; statistics omitted where reliability < 0.3.

## Results

### 1. The tubelet shortcut

![Direction decoding by layer](docs/figures/fig1_shortcut.png)

| Direction R² | layer 0 | layer 4 | layer 8 | layer 12 | layer 23 |
|---|---|---|---|---|---|
| `velocity`, pretrained | 0.83 | 0.96 | 0.98 | 0.99 | 0.99 |
| `velocity`, random weights | 0.83 | 0.82 | 0.81 | 0.81 | 0.81 |
| `velocity_centered`, pretrained | 0.80 | 0.97 | 0.99 | 0.99 | 0.98 |
| `velocity_centered`, random weights | 0.86 | 0.87 | 0.86 | 0.87 | 0.86 |
| `velocity_stepped`, pretrained | 0.00 | 0.32 | 0.91 | 0.97 | 0.91 |
| `velocity_stepped`, random weights | 0.00 | – | 0.00 | 0.00 | 0.00 |

Centring the trajectories changes nothing, so the early signal is not the ball's mean position.
It is present without training, so it is available in the input itself. It disappears when
nothing moves inside a tubelet. On stepped videos, speed reaches 0.52 at layer 1 and 0.86 at
layer 2, well before direction (0.32 at layer 4, 0.17 at layer 5, 0.60 at layer 6, 0.91 at
layer 8); the ordering of the two variables matches the paper.

Three checks on the renders themselves:

| Check (`velocity`, direction R² at layer 0) | pretrained | random weights |
|---|---|---|
| 1 m/s: about 1.2 px of movement per frame | 0.59 | 0.85 |
| 2–6 m/s: 2–7 px per frame | 0.80–0.88 | 0.95–0.98 |
| 7 m/s: about 8 px per frame (half a patch) | 0.65 | 0.87 |
| 256 × 256 input, all speeds | 0.87 (0.94 at layer 1) | – |

The camera already shows the whole 8 m floor, so the ball moves as few pixels per frame as this
scene allows. About one pixel between the two frames of a tubelet is enough, and the untrained
network reads it better than the trained one. Each speed has only 56 videos, so single values
are noisy; the dips at 1 and 7 m/s are not interpreted. Right panel of the figure in section 6.

### 2. Temporal order and local attention

![Shuffle detection](docs/figures/fig2_temporal_order.png)

| Intact vs tubelet-pair shuffled (accuracy) | 5 | 6 | 7 | 8 | 9 | 10 | 11 |
|---|---|---|---|---|---|---|---|
| no ablation | 0.75 | 0.96 | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| local attention removed at layers 5–6 | 0.74 | 0.78 | 0.83 | 0.82 | 0.86 | 0.95 | 0.99 |

![Attention distance](docs/figures/fig4_attention_distance.png)

The layer-mean spatial attention distance is lowest at layers 5 and 6 (3.8 and 3.5 patches).
Heads attending almost entirely within their own patch and tubelet appear from layer 4
(most local head: 0.27 patches, 0.20 tubelets) and persist to about layer 10.

### 3. Attention ablations

![Ablations](docs/figures/fig3_ablations.png)

| Read at layer 10 | direction R² | speed R² |
|---|---|---|
| `velocity`, no ablation | 0.99 | 0.98 |
| `velocity`, layers 7–8, combined (and / or) | 0.98 / 0.98 | 0.99 / 0.99 |
| `velocity`, layers 1–4, combined (or) | 0.98 | 0.98 |
| `velocity_stepped`, no ablation | 0.94 | 0.96 |
| `velocity_stepped`, layers 7–8: spatial s=7 / temporal t=3 / combined | 0.89 / 0.94 / 0.90 | 0.95 / 0.91 / 0.96 |
| `velocity_stepped`, layers 4–6, combined | **0.58** | 0.97 |

On ordinary videos no ablation affects direction, consistent with direction being available
within tokens. On stepped videos, the layer 4–6 ablation also lowers direction at layers 12
(0.97 → 0.87) and 23 (0.91 → 0.77), so later layers recover only part of it.

### 4. Dimensions and steering

![Dimensions](docs/figures/fig5_dimensions.png)

| Direction | layer 4 | 6 | 8 | 10 | 12 | 23 |
|---|---|---|---|---|---|---|
| `velocity`: orthogonal-probe dimensions | – | 66 | 70 | 66 | 74 | 64 |
| `velocity_stepped`: orthogonal-probe dimensions | 2 | 2 | 48 | 18 | 42 | 34 |
| R² after erasing 2 dimensions (both sets) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

(`velocity` layer 0: 92 dimensions. At `velocity_stepped` layers 4–6 the first probe already scores
below threshold, R² 0.18 and 0.65, so the sequence stops.) In tests on synthetic data with a
direction signal planted in exactly two dimensions and anisotropic noise, the orthogonal-probe
procedure reported 4–14 dimensions; it removes probe weight directions, which differ from the
signal directions when the noise is anisotropic.

![Steering](docs/figures/fig6_steering.png)

| Decoded error to 90° | none | 1 probe | 5 probes | 10 probes | mean shift, 2 dims | mean shift, 7 dims |
|---|---|---|---|---|---|---|
| `velocity`, layer 8 | 93.5° | 85.5° | 24.2° | 4.9° | 7.7° | 4.4° |
| `velocity_stepped`, layer 10 | 95.3° | 82.1° | 11.0° | 6.0° | 36.3° | 15.2° |

On stepped videos the direction main effect accounts for 3–18% of the total activation variance
(9–45% on ordinary videos) and the condition means are less reliable (split-half 0.40 at layer
10), which plausibly makes mean-based shifts noisier than trained probes. Injecting the layer-8 shift into
every token of the running network (ordinary videos, 64 held-out videos) gives a decoded error
of 3–5° at layer 8, 12° at layer 9, 32° at layer 10 and 79° at layer 11, close to the unsteered
91° thereafter. Each later layer is read by a probe trained on unsteered activations at that
layer, so this shows that those probes stop reading the target, not why: the true motion is
still visible in every token of these videos, and the edit may also persist in a form the probes
do not read. Repeating this on stepped videos, with per-token edits, would separate these.

### 5. Shape of the direction code

![Direction shape](docs/figures/fig7_direction_shape.png)

| Stepped, 24 directions | reliability | harmonic 1 | harmonic 2 | harmonic 4 | ring order |
|---|---|---|---|---|---|
| layers 0–2 | ≤ 0.10 | – | – | – | – |
| layer 3–4 | 0.35–0.37* | 0.00 | 0.00 | 0.27–0.32 | 0.07–0.09 |
| layer 8 | 0.47 | 0.77 | 0.02 | 0.15 | 0.80 |
| layer 11 | 0.64 | 0.83 | 0.15 | 0.01 | 0.99 |
| layer 16 | 0.58 | 0.40 | 0.58 | 0.01 | 0.45 |
| layer 23 | 0.69 | 0.34 | 0.55 | 0.07 | 0.44 |

\* The precomputed shapes in the explorer's results bundle
(`results/vjepa2-l/stepped24/acts/shapes/direction_deg.csv`) give reliability 0.19–0.21 at
layers 3–4, below the 0.3 threshold, and so no shape statistics there. The cause of the
difference has not been checked (the two computations may split the videos into halves
differently); either way, the layer 3–4 structure is not robust. From layer 8 on both agree closely (for example ring order 0.80 / 0.80 at layer 8 and
0.99 / 0.99 at layer 11; reliability 0.47 / 0.39 and 0.64 / 0.59).

Harmonics 1 and 2 together carry about 90% of the direction-related variance from layer 12 on: a
closed curve in four dimensions that winds once (direction) and twice (axis of motion).
Decoding remains high (R² 0.91–0.97), so direction is still recoverable while the dominant
geometry is axis-like. Reliability dips at layers 5–7 and 9–10 on both the 8- and the
24-direction stepped sets; this is not explained here. With 8 directions, harmonic 4 also absorbs
higher harmonics (aliasing), which overstated it at layers 8–10.

On ordinary videos the direction ring is already ordered at layer 4 (ring order 0.95) but
flattened (circularity 0.37), becomes round at layers 8–16 (circularity 0.87–0.94) and develops a
second harmonic toward the output (0.45 at layer 23).

### 6. IntPhys

![IntPhys and layer-0 direction by speed](docs/figures/fig8_intphys_and_speed.png)

| Possible vs impossible accuracy | layer 0 | 4 | 6 | 8 | 12 | 16 | 23 |
|---|---|---|---|---|---|---|---|
| per video, all blocks | 0.52 | 0.55 | 0.58 | 0.58 | 0.65 | 0.68 | 0.64 |
| per video, object permanence block only | 0.52 | 0.57 | 0.58 | 0.62 | 0.64 | 0.72 | 0.68 |
| paired, all blocks | 0.54 | 0.61 | 0.78 | 0.82 | 0.91 | 0.89 | 0.88 |
| random folds that split matched scenes (logistic probe) | 0.25 | 0.28 | 0.31 | 0.32 | 0.44 | 0.55 | 0.53 |

AdamW sweep and grouped 5-fold cross-validation (all four videos of a scene in one fold) unless
stated. The labels are balanced: 60 possible and 60 impossible videos per block, and every scene
has two of each. Judged one video at a time, the probe must recognise an impossible event in a
scene it has never seen, and differences between scenes dominate. Paired scoring compares each
impossible video with the possible videos of the same scene, so scene appearance cancels. The
sharpest rise is at layers 4–7 (0.61 → 0.85), next to the layers where tubelet-order detection
jumps (section 2); fold-to-fold variation is largest there (SD 0.06–0.10). Splitting matched
scenes across folds pushes accuracy below chance, because a video's near-identical twin with the
opposite label is then in the training set; leakage of that kind does not explain the paper's
higher numbers. A logistic probe with fixed regularisation gives the same paired curve within 0.03 from layer 8
on and within 0.06 at layers 5–7 (`docs/results/intphys_scoring_check.csv`).
With random weights the same probes give 0.50 at every layer, per video and paired
(`docs/results/random_weights_kubric_intphys.csv`).

### 7. Does the predictor use direction?

Layer 8, ordinary (`velocity`) videos unless stated. "Approach" is the steer's change in error to
the target video's future relative to no steering (z over videos; negative = closer). "Own" is the
change in error to the video's own future (positive = further). Pull compares the steer with the
permuted and random controls (z ≥ 2 = closer than the control).

| Steer | Size (× activation norm) | Probe at layer 8, error to target | Approach z | Gap z | Pull z (permuted, random) | Rule |
|---|---|---|---|---|---|---|
| paper subspace, 20 probes, ×1 / ×4 / ×16 | 0.02 / 0.09 / 0.36 | 4.9° (×1) | −1.2 / −2.6 / −1.7 | −2.4 / −3.0 / −5.9 | −0.1, −0.8 / +1.6, +2.2 / +6.0, +5.1 | fail / fail / fail |
| paper subspace, 35 probes, ×1 / ×4 / ×16 | 0.03 / 0.11 / 0.44 | 5.0° (×1) | −0.8 / −1.7 / +2.9 | −1.2 / −2.6 / −4.7 | +0.9, −0.6 / +2.6, +2.2 / +2.2, +1.8 | fail / fail / fail |
| ring, 90°, sample A (seed 0, 32 videos), sizes 0.1 / 0.2 / 0.4 | 0.1 / 0.2 / 0.4 | – | −3.8 / −4.2 / −3.3 | −5.2 / −6.6 / −9.0 | +4.8, +2.2 / +8.0, +5.2 / +10.4, +8.8 | pass / pass / pass |
| ring, 0°, sample B (seed 1, 48 videos) | 0.40 | – | −3.8 | −11.4 | 11.2–12.6* | pass |
| ring, 90°, sample B | 0.40 | – | −1.6 | −9.3 | 8.7–12.9* | fail |
| ring, 225°, sample B | 0.40 | – | +3.3 | −8.0 | 3.8–7.4* | fail |
| ring, 90°, sample A, layers 4 / 6 / 10 / 12 | 0.40 | – | +9.4 / −1.4 / +5.3 / +2.7 | −0.8 / −8.6 / −5.9 / −12.1 | −0.3, +0.9 / +8.5, +6.4 / −0.6, −1.5 / +1.5, +1.7 | fail at all four |
| ring fitted on stepped videos, applied here | 0.40 | – | +8.3 | +1.4 | −2.2, −3.8 | fail |
| stepped: paper subspace, 20 probes, ×1 / ×4 / ×16 | 0.01 / 0.05 / 0.18 | 15.7° (×1) | −4.2 / −5.2 / −6.4 | −0.5 / −0.5 / −3.2 | +1.6, +0.5 / +3.4, +3.6 / +4.4, +5.1 | fail / fail / pass† |
| stepped: ring, layers 10 / 14 / 18 | 0.40 | – | +10.6 / +12.8 / +13.1 | −3.1 / −7.6 / −9.1 | −4.6, −7.4 / −3.1, −3.8 / −0.7, −1.2 | fail at all three |

\* Range over the permuted, random and shuffled-label controls, transcribed from the runs' summaries.
† Not supported by the other measures: the direction read from these predictions is 116° from the
target (114° unsteered) and the share of predictions closer to the target video's future than to
their own is unchanged (28%).

Sample A is one random draw of 32 videos; its three ring runs at layer 8 and 90° (the 0.4 run was
repeated) use the same videos, so they are not independent replications. Sample B is a second
draw of 48 videos.

- At the size the paper's method produces, the predicted future is unchanged in every measure
  (direction read from it: 106° from the target, against 109° unsteered; 3% of predictions
  closer to the target video's future than to their own, as without steering).
- Almost every steer that beats a control on pull also damages the prediction less than that
  control (the exception: stepped videos, layer 18, against the shuffled-label control). Pull
  alone therefore cannot separate "moves towards the target" from "does less damage"; the
  approach column is the measure that does.
- On stepped videos the paper's steer brings predictions closer to *both* futures by similar
  amounts, which is not specific to direction; the direction read from the predictions does not
  change (113–116° against 114°).
- The ring steer moves predictions away from their own future in every run, but towards the
  target video's future only on sample A at 90° and on sample B at 0°. On sample B at 90° the
  approach is in the same direction but weaker (z −1.6). Whether this is a real but
  sample- and target-dependent effect or noise is not settled; a run on all 392 videos at
  several targets would decide it.
- A ring fitted on stepped videos and applied to ordinary videos does not steer them (pull z
  −2.2, −3.8; no predictions flip towards the target video). At layer 8 the direction ring
  accounts for 31% of the held-out activation variance on ordinary videos and 5% on stepped
  videos; the two rings' 4-dimensional spans are at a mean principal angle of 62° (87° for random
  subspaces). They are partly shared, mostly different.
- On stepped videos at layer 14 the linear reader read the ring-steered predictions as 32° from
  the target (controls 101–113°) while the predictions moved away from the target video's
  future. A readout of a steered representation is therefore weak evidence that the model uses
  what was steered.
- A nearest-neighbour reader of the predicted future (cosine, 5 neighbours, leave one video out)
  reads unperturbed predictions only to 38–44° on ordinary videos and 61° on stepped videos, so it
  is a weak check. On ordinary videos it reads the ring steer at 0° as 66° from the target
  (controls 76–91°) and at 90° as 73° and 101° in the two runs (controls 92–98° and 112°).
- In the layer sweep (sample A, 90°), only layer 8 passes. Layer 6 beats the controls on pull and
  gap but does not bring predictions closer to the target video's future than no steering
  (approach z −1.4); with pull alone it had passed.

Numbers: [`docs/results/steering_through_predictor.csv`](docs/results/steering_through_predictor.csv)
(transcribed). An interpretation consistent with these results, not tested directly: on ordinary
videos the steerable direction code relies on motion within tokens; but the ordinary-video effect
itself is not yet established.

### 8. Random weights and rotated videos

Two questions from review: does the direction signal that appears at layer 8 also appear in an
untrained network, and what happens when the videos are rotated?

| Direction R² | layer 0 | layer 8 | layer 12 | layer 23 |
|---|---|---|---|---|
| Kubric stepped, pretrained | 0.22 | 0.92 | 0.98 | 0.98 |
| Kubric stepped, random weights | 0.20 | 0.21 | 0.21 | 0.22 |

The rise on stepped videos is learned; the trained network's layer-0 value equals the untrained
one's. On this renderer an untrained network gives about 0.2 rather than the 0.00 of this
repository's own renderer.

Rotation: `rotate` copies the ordinary Kubric velocity set with every frame rotated (labels
shifted to match); `probe-transfer` fits a ridge probe on all original videos and tests it on all
rotated ones, layer by layer.

| Mean R² on rotated videos (ordinary Kubric) | layers 0–2 | layers 3–7 | layers 8–17 |
|---|---|---|---|
| rotated 90° | 0.00 | 0.80 | 0.95 |
| rotated 45° | 0.15 | 0.13 | 0.79 |
| rotated 22.5° (angles not trained on) | 0.69 | 0.14 | 0.85 |

R² is clipped at −1 before averaging. Per-layer values swing (for example 0.64 at layer 10 and
−0.76 at layer 6 for 45°), so stage boundaries are approximate; per-layer values and angular
errors are in `docs/results/rotation_transfer.csv`. On stepped videos, transfer fails at layers
0–10 for 45° and 22.5° and is good only at layers 13–16 (R² 0.67–0.91).

A 90° rotation keeps straight motion straight on the patch grid; 45° turns it diagonal; both
turn the lighting, shadows and floor gradient. Transfer at layers 3–7 under 90° but not 45°
therefore points to the grid's orientation rather than to lighting. At layers 0–2 even 90°
fails, so the code there is tied to the image in a way these tests do not separate (lighting,
appearance, or a pixel-exact pattern). From layer 8 both rotations transfer, and in-between
angles are read with errors of 5–14° at many layers (snapping to the nearest trained angle
would give about 22°), consistent with a smooth, ring-like code.

This is consistent with the paper's account in one sense: a direction code that generalises
across rotations appears at about its emergence zone, while a local, grid-tied one is readable
earlier. It is one model, one synthetic set and single linear probes; the per-layer variability
is large.

## Limitations and open questions

- **Stepped videos are out of distribution.** Natural video never freezes for two frames, so the
  late emergence on stepped videos may partly reflect unfamiliar motion rather than the model's
  normal computation. Slow speeds, which shrink within-token displacement without making motion
  jerky, leave direction decodable at layer 0 (R² 0.59 at about 1 px per frame); motion blur has
  not been tried.
- **The main disagreement is unexplained.** Any continuously moving ball, including the paper's,
  moves within each two-frame tubelet, so within-token motion is presumably present in the
  paper's videos too. Why it does not make direction decodable early there is not known.
  Candidate differences: rendering (the paper uses Kubric/Blender with a perspective camera 10 m
  above the floor, rendered at 256 × 256; here a flat-shaded orthographic renderer),
  preprocessing, probe details, or an error in this repository. Two candidates are now less
  likely: the early signal does not depend on speed or input resolution here, and the same
  pipeline reproduces the paper's IntPhys emergence on the paper's own videos (with paired
  scoring).
- **Kubric, layer numbering and probe training do not account for it.** The velocity set was
  re-rendered with Kubric following the paper's App. A.1.2 (`scripts/kubric_ball.py`,
  [docs/KUBRIC.md](docs/KUBRIC.md); unstated settings such as the camera lens, colours and
  light are recorded with the renders). With this repository's layer numbering (layer 0 = output
  of the first block), direction R² at layer 0 is 0.85 on Kubric videos against 0.83 on this
  repository's renderer, so the renderer makes no difference. With the numbering of Hugging
  Face's `hidden_states` (layer 0 = patch embedding), layer 0 drops to 0.21 (ridge) or 0.17 (the
  paper's AdamW sweep), close to the paper's 0.22, but speed at layer 0 drops too (0.31 and
  0.26, against about 0.85 in the paper), and from layer 1 direction is high again (0.80–0.85
  at layer 1, 0.90–0.93 at layer 3). Training the AdamW sweep on unstandardised activations
  gives the closest curve (direction 0.62–0.94 at layers 1–7, speed 0.81–0.96), still above the
  paper's direction values (0.33–0.67) and without its jump at layer 8. No combination tried
  reproduces the paper's low, jagged stretch at layers 1–7 followed by the jump at layer 8
  ([table](docs/results/kubric_direction_speed_layers0-8.csv); the paper's values are read off
  its figure). The cause is most likely a detail of the paper's pipeline that its text does not
  state (probe training length and batch, target encoding, preprocessing, or what its layer 0
  is); this is a question for the authors, not evidence that the paper's curve is wrong.
- **Kubric stepped videos come closest to the paper's direction curve.** With the ball held
  still within each two-frame tubelet, direction R² on Kubric videos is 0.22, 0.23, 0.27, 0.32,
  0.44, 0.55, 0.70, 0.84 and 0.92 at layers 0–8 (ridge; the AdamW sweep gives 0.19–0.90),
  against the paper's 0.22, 0.33, 0.38, 0.53, 0.52, 0.67, 0.55, 0.50 and 0.95 read off Fig. 2c:
  a mean absolute difference of about 0.13 per layer, against about 0.43 for ordinary Kubric
  videos. The sigmoid inflection falls at 23–26% of depth (layers 5–6). Speed on stepped videos
  matches the paper from layer 2 on (0.89–0.97 against 0.85–0.96) but not at layers 0–1
  (0.21–0.41 against about 0.84). One possible reading, not tested: if the paper's pipeline
  repeated or resampled frames when feeding 16-frame clips to the 64-frame model
  (`vjepa2-vitl-fpc64-256`), each tubelet would contain no motion, as here. This would not by
  itself explain the paper's early speed values. It is a question for the authors.
- **Acceleration on Kubric videos matches the paper's claim** that acceleration is available
  early: its magnitude is read with R² 0.88–0.91 at layer 0 (the paper shows about 0.78), and
  its x and y components with 0.67–0.79.
- **The published version of the paper** (ICML 2026, PMLR 306) describes the ball datasets as
  the preprint does, again without camera intrinsics, materials or lighting values. Read from
  its figures (approximate): direction R² at layer 0 is about 0.22 (Fig. 2c) and 0.26 (Fig. 18a,
  mean-pooled), but about 0.70 for probes trained and tested on one half of the frame (Fig. 18b,
  in-distribution), so the paper's own layer-0 value depends on the probe. The input
  resolution is given as 256 × 256 in App. D.4 and 224 × 224 in App. C.6. Its formal emergence
  criterion (App. D.2: sigmoid fit R² > 0.9, inflection at ≤ 50% of depth, peak R² ≥ 0.1) is
  also met by this repository's ordinary-video direction curve, whose fitted inflection lies
  before layer 0; the difference from the paper is the rise from layer 0 (0.17 here, about
  0.73 in Fig. 2c), not the criterion. `physprobe pez` reports both.
- **Single runs.** No repeated seeds or resampled splits. Fold standard deviations are in the
  copied tables (typically 0.003–0.06).
- **Some numbers are transcribed by hand** from printed command output rather than copied from
  result files (listed in [`docs/results/README.md`](docs/results/README.md)), and the probe
  solver for the random-weights runs is not recorded in the result files.
- **Not independently checked.** The code was written for this project with heavy use of an AI
  coding assistant. The self-test checks the analyses on planted structure, but the pipeline has
  not been reviewed by anyone else.
- **Settings not specified in the paper**, chosen here: resolution 224 (the checkpoint was
  trained at 256), frame sampling (for IntPhys, 16 frames spread over each ~100-frame clip, which
  can thin out the single frame where a possible and an impossible video first differ),
  cross-validation groups, how IntPhys accuracy is scored, probe epochs, the meaning of
  "combined", which layers are read out after ablation, and which heads are ablated (all).
- **The decision rule for Results 7 changed twice after seeing data** (pull alone; then with
  approach; then with gap; see Methods). Each change closed a way of passing without steering,
  and each was prompted by a specific run. All measures are reported so any version of the rule
  can be applied. A rule fixed before new data is still needed: the next runs should be judged
  by the current rule without further changes.
- **Steering tests are small.** 32–48 steered videos per run, single seeds per condition,
  three targets; the edit is the same vector added to every token, which is a crude edit and
  does not target the ball's tokens. Results 7 is a negative result about effects of this size
  and kind, not evidence that the model does not use direction.
- One model size.

## Reproducing

```bash
pip install -e ".[gui]"
python -m physprobe selftest                  # 60 checks on planted structure, no weights needed
bash scripts/run_replication.sh               # paper protocol, including propagated steering
bash scripts/run_controls.sh                  # centred / stepped / shuffled-pair controls and ablations
python -m physprobe gui                       # explore the results
```
