# Status

Where the project stands, and what has to happen before any number here can be called physical.

## The question

How well do simulated compliant-mechanism designs carry over to parts printed on an ordinary FDM
printer, and can the difference be predicted? The toolkit is the software half: it converts,
simulates, exports printable parts, and measures them from video.

## Done

| Part | State |
|---|---|
| Rigid four-bar kinematics | working, checked against hand-computed and independent solutions |
| Flexure sizing, feasibility, design search | working |
| Pseudo-rigid-body model | working; corrected in December 2026, see [physics.md §5](physics.md) |
| Nonlinear beam model | working, checked against exact cantilever solutions |
| First-order stiffness matrices | working, checked against published cases |
| Printable CAD, print sheets, test coupons | working, **nothing printed yet** |
| Camera tracking and its uncertainty | working on synthetic images, **no real footage yet** |
| Web page and local UI | working |
| Dataset generation (`cmtool generate`) | not started |

## Still a placeholder

Nothing the toolkit outputs is a physical prediction until these are measured. Each lives in
`configs/` with `status: placeholder`.

| Quantity | How it will be measured |
|---|---|
| thinnest printable flexure | flexure coupon |
| Young's modulus | cantilever coupon |
| allowable strain | strips bent round posts of decreasing radius |
| density, flow ratio | weighing a printed strip; slicer calibration |

Flow calibration matters more than it looks: a 5% flow error is a 5% thickness error, which is
about 16% on stiffness, because stiffness goes with the cube of thickness.

## Next, in order

1. Print the flexure and cantilever coupons ([`examples/coupons/`](../examples/coupons/)), measure
   them, and put the results in the configs with dates and conditions.
2. Print the strain coupon and set the allowable strain.
3. Decide between 0.4 and 0.6 mm flexures, and regenerate the designs if needed.
4. Print the pilot mechanisms ([`examples/mechanisms/`](../examples/mechanisms/)) and the
   [demo pair](../examples/demo_pair/): the same four-bar once with pins, once with flexures.
5. Calibrate the camera and run the known-motion test: a rigid bar on a pin, whose path is a
   circle that can be computed exactly.
6. Film the mechanisms, measure input torque, and compare.

Parts exported before 28 December 2026 have their flexures in slightly wrong places. Use the
files as they are now.

## What a measurement can and cannot settle

- **The coupler path does not test stiffness.** With a prescribed input and no load, geometry
  fixes it. Input torque is what tests the modulus and the flexure thickness.
- **Neither will choose between the two models.** They differ by about 0.05 mm on path and 3% on
  torque, which is probably below what a camera and hanging weights resolve. An earlier version of
  this project planned around a difference of 0.46 mm and 50%; that was our own error.
- **What is worth measuring** is how far a real part departs from both. Nobody knows that size
  yet, so the camera's uncertainty should be measured first and made as small as is practical.

## Hardware

| | |
|---|---|
| Printer | Anycubic Kobra 2 Neo for all parts; Bambu Lab A1 held for a later comparison |
| Settings | 0.4 mm nozzle, 0.2 mm layers, flat on the bed so flexures bend in-plane |
| Slicer | OrcaSlicer with the **Arachne** wall generator. The classic one can thin or drop a flexure-thin wall |
| Material | eSun PLA; product line, colour and lot still to be recorded |
| Torque rig | dead weight on a thread over a pulley, since the part lies flat and the pull is horizontal |
