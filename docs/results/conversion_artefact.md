# Placing flexures by their ends moves the path far more than the choice of model does

**Status: a computational result, reproducible today — with one placeholder dependency,
stated up front.** Both curves compared are rigid kinematic simulations, so no material
constant enters the *comparison*: the scaling law below, and the ratio of artefact to
modelling error, hold whatever the material turns out to be.

What does depend on unmeasured data is the **flexure lengths**. Those come from the sizing
rule, which divides by `allowable_strain` — currently a placeholder. So the absolute
millimetres in the first table move when the strain coupon is measured. The figure carries
the placeholder caveat for exactly this reason. The scaling result does not: it is measured
by forcing the length, so it is independent of how the length was chosen.

Regenerate with `cmtool figures --only conversion_artefact`; the figure is
[`docs/figures/conversion_artefact.png`](../figures/conversion_artefact.png).

---

## The claim

When a rigid linkage is converted to a compliant one, each pin joint is replaced by a
flexure. A flexure joint does not pivot at its end: the bodies it joins turn about its
**middle**. Drop the flexures in so that their *ends* land on the original joint coordinates
and every pivot is displaced by half a flexure. Every effective link length changes, and the
coupler path moves.

That displacement is a **conversion artefact**: bookkeeping, not physics. On our three pilot
four-bars it is 25 to 84 times larger than the difference between the pseudo-rigid-body model
and the beam FEA.

## The measurement

Two rigid simulations of the same linkage over the same arc, at 41 matched input angles. The
only difference is where the flexures were placed:

- **pivot-matched**: the flexure's pivot lands on the original joint (the default);
- **unmatched**: flexures dropped in by extending links to the old joint coordinates
  (`placement="unmatched"`, kept so that this can be measured).

## Result across the three pilots

Flexures sized by the default rule at 0.6 mm thickness, arcs fitted to a 22° worst-joint
excursion.

| design | flexure length (mm) | artefact mean / max (mm) | PRBM-vs-FEA mean / max (mm) | ratio of means |
|---|---|---|---|---|
| `fb_02_0052` | 7.48 to 8.74 | **1.064** / 2.205 | 0.043 / 0.122 | **25** |
| `fb_02_0090` | 6.60 to 8.87 | **3.206** / 4.019 | 0.047 / 0.099 | **68** |
| `fb_02_0203` | 7.09 to 8.71 | **3.512** / 4.576 | 0.042 / 0.103 | **84** |

## How it scales

Forcing the flexure length from 2 to 12 mm, the mean path shift is proportional to the pivot
displacement, `k · L/2`, where `k` depends only on the linkage geometry:

| design | k (mean) | k (max) | spread over L = 2 to 12 mm |
|---|---|---|---|
| `fb_02_0052` | 0.254 | 0.527 | 1.4% |
| `fb_02_0090` | 0.942 | 1.187 | 3.2% |
| `fb_02_0203` | 0.993 | 1.281 | 6.2% |

`k ≈ 1` is normal: on two of three designs the coupler path moves about as far as the pivots
do. There is no built-in attenuation to rely on.

## We were caught by a version of this ourselves

Until 28 December 2026 this toolkit placed longer flexures by Howell's pivot, 0.265 L from
the root, instead of the middle ([physics.md section 5](../physics.md)). That is the same
artefact at about half its size, and it was in our own "pivot-matched" designs. It made the
PRBM-to-FEA path gap look 3 to 10 times larger than it is, and an earlier version of this
page used those inflated gaps in the table above. The tests now compare the pivot with beam
theory and with the beam FEA, not only with the constants it was built from.

## Why this matters for anyone doing rigid-body replacement

1. **Place flexures by the point the bodies turn about.** The correction is free, and it
   removes an error much larger than the modelling error you are trying to study.
2. **Check that point independently.** A published pivot position is tied to a definition of
   angle and a loading case. Reading it off a beam solution takes a minute.
3. **An artefact and a real difference look alike.** Both are smooth, systematic offsets that
   depend on angle. Nothing in a measured path separates them.

## Caveats

- **Rigid kinematics only.** Both curves come from the rigid solver. The artefact is a
  kinematic displacement, and adding compliance to both sides would not remove it, but the
  numbers here are not a compliant-mechanism prediction.
- **Three designs, one family.** All are planar four-bars from the same search, with link
  lengths of 64–84 mm and similar arcs. `k` is a geometric sensitivity and will differ for
  other topologies and for coupler points placed differently on the coupler.
- **`L` is set by the strain rule.** If the flexure coupon says 0.4 mm prints reliably, the
  lengths fall and the artefact falls with them, in proportion.
- **The unmatched variant is one particular wrong answer.** It is the most common one, and
  the one the toolkit would have produced by accident, but a different careless convention
  would give a different number.

## Reproducing the numbers

```bash
cmtool figures --only conversion_artefact --out docs/figures
```

The per-design and scaling tables came from two rigid sweeps per configuration, using
`cmtool.api.convert` with `placement` set both ways and `cmtool.metrics.paths.compare_paths`
at matched input angles. The figure's manifest entry in
[`docs/figures/figures.json`](../figures/figures.json) records the design, the numbers and
the code commit that produced them.
