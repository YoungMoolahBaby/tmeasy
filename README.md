# tmeasy

Pure-Rust, zero-dependency implementation of G. Rill's **TMeasy** handling tyre
model with first-order tread relaxation dynamics, pneumatic trail, and
speed-dependent rolling resistance.

## Why TMeasy + tread relaxation?

General-purpose rigid-body physics engines model contact friction as a function
of sliding *speed*, not *slip*. Below the friction limit, that makes a rolling
tyre 20–60× too stiff at highway speed so cars snap-corner on a tenth of a
degree of steering.

`tmeasy` separates vertical load from horizontal grip: let your physics engine
(Rapier, Avian, MuJoCo, PhysX, or a custom integrator) carry the normal load on
a frictionless contact, and let `Tread::force` supply realistic combined
longitudinal + lateral tyre forces:

- **Five-parameter TMeasy curves** (`df0`, peak `fm` at `sm`, sliding `fs` from
  `ss`) with quadratic load sensitivity and combined-slip blending.
- **Engineer's sizing guess** (`TyreSpec::passenger_car`) directly from sidewall
  dimensions (`275/35 R20`) and load rating (`850 kg`).
- **First-order tread dynamics** (`Tread::force`) giving physical relaxation
  lengths at any speed, clean stability down to walking pace (`0.2 m/s`), and a
  parked tyre that holds on a 20 % grade without creeping.
- **Self-aligning torque** (`TyreSpec::pneumatic_trail`,
  `TyreSpec::aligning_torque`) that naturally centres free steering and fades as
  the contact patch approaches breakaway.
- **Zero dependencies** in the core crate, plus an optional `harness` feature
  providing a pure-Rust single-wheel rolling dynamometer (`tmeasy::harness::Rig`)
  to bench-test your own tyre specs.

## Usage

```toml
[dependencies]
tmeasy = "0.1"
```

```rust
use tmeasy::{Tread, TyreSpec};

// 275/35 R20 passenger tyre, load index 102 (850 kg).
let spec = TyreSpec::passenger_car(0.275, 0.35, 20.0 * 0.0254, 850.0);
let mut tread = Tread::default();

// Wheel moving at 30 m/s with 2 degrees of slip angle under 3500 N vertical load.
let v = 30.0_f64;
let angle = 2.0_f64.to_radians();
let ground = [v * angle.cos(), -v * angle.sin()];
let rolling = v * angle.cos();

let force = tread.force(&spec, 3500.0, ground, rolling, 1.0, 0.002);
let sat = spec.aligning_torque(3500.0, -ground[1] / (rolling.abs() + tmeasy::V_NUM), force[1], 0.025);
```

### Bench-testing tyres with `harness`

Enable the optional `harness` feature to test custom `TyreSpec` parameters on a
pure-Rust rolling flat-trac rig:

```toml
[dev-dependencies]
tmeasy = { version = "0.1", features = ["harness"] }
```

```rust
use tmeasy::{TyreSpec, harness::Rig};

let spec = TyreSpec::passenger_car(0.225, 0.45, 17.0 * 0.0254, 670.0);
let mut rig = Rig::new(spec, 350.0, 4.0, false); // 350 kg corner load, 4° slip angle
rig.roll(100.0 / 3.6);                           // 100 km/h
let res = rig.hold(100.0 / 3.6, 0.0, 3.0);
println!("lateral force: {:.0} N (steady curve: {:.0} N)", res.force[1], res.steady[1]);
```

## References & attribution

- G. Rill, *Road Vehicle Dynamics: Fundamentals and Modeling* (CRC Press, 2012),
  and *"An Engineer's Guess on Tyre Model Parameter Made Possible with TMeasy"*.
- Project Chrono `ChTMeasyTire` (Rainer Gericke; Copyright (c) 2023
  projectchrono.org, BSD-3-Clause — see [`NOTICE`](NOTICE)): combined-slip
  characteristic, load interpolation, and passenger-car parameter guess
  (`GuessPassCar70Par`).
- H. B. Pacejka, *Tire and Vehicle Dynamics*, 3rd ed., ch. 7 (relaxation lengths).
- J. Y. Wong, *Theory of Ground Vehicles* (radial tyre rolling resistance).

## License

Dual-licensed under either of:

- MIT license ([LICENSE-MIT](LICENSE-MIT))
- Apache License, Version 2.0 ([LICENSE-APACHE](LICENSE-APACHE))

at your option. See [`NOTICE`](NOTICE) for third-party BSD-3-Clause attribution.
