//! **tmeasy**: G. Rill's TMeasy handling tyre model with first-order tread
//! relaxation dynamics, in pure zero-dependency Rust.
//!
//! General-purpose rigid-body contact friction is not a tyre: below its Coulomb
//! limit, velocity-proportional friction pushes harder as speed rises, making
//! a tyre orders of magnitude too stiff at highway speed. On a real tyre, grip
//! comes from **slip** — slip angle laterally and slip ratio longitudinally —
//! lagged by the tread's **relaxation length**.
//!
//! ## Model overview
//!
//! - **Steady force ([`TyreSpec::steady`], [`characteristic`]):** TMeasy's
//!   five-parameter curve per direction (`df0` initial slope, peak `fm` at slip
//!   `sm`, sliding force `fs` from slip `ss`), interpolated quadratically in
//!   load between nominal and double-nominal load and blended across combined
//!   longitudinal + lateral slip.
//! - **First-order tread dynamics ([`Tread::force`]):** The contact patch
//!   deflects like a spring-damper (`c`, `d`) before sliding, producing physical
//!   relaxation length at any speed and holding a parked tyre still on a slope
//!   without creeping or oscillating at walking pace.
//! - **Self-aligning torque ([`TyreSpec::pneumatic_trail`],
//!   [`TyreSpec::aligning_torque`]):** Rill's pneumatic trail model (falling to
//!   zero as the patch saturates) so free steering naturally finds straight
//!   ahead and communicates breakaway.
//! - **Rolling resistance ([`TyreSpec::rolling_resistance`]):** Speed-dependent
//!   radial tyre rolling drag smoothed cleanly through standstill.
//! - **Optional bench rig (`harness` feature):** Enable `features = ["harness"]`
//!   for `harness::Rig`, a zero-dependency single-wheel rolling dynamometer
//!   for validating custom [`TyreSpec`] curves across speeds, loads, and slopes.
//!
//! ## Quick start
//!
//! ```
//! use tmeasy::{Tread, TyreSpec};
//!
//! // 275/35 R20 passenger tyre, load index 102 (850 kg).
//! let spec = TyreSpec::passenger_car(0.275, 0.35, 20.0 * 0.0254, 850.0);
//! let mut tread = Tread::default();
//!
//! // Wheel rolling at 30 m/s with a 2-degree slip angle under 3500 N load.
//! let v = 30.0_f64;
//! let slip_angle = 2.0_f64.to_radians();
//! let ground = [v * slip_angle.cos(), -v * slip_angle.sin()];
//! let rolling = v * slip_angle.cos();
//!
//! let mut f = [0.0; 2];
//! for _ in 0..500 {
//!     f = tread.force(&spec, 3500.0, ground, rolling, 1.0, 0.002);
//! }
//! assert!(f[1] > 1500.0); // steady lateral cornering force (N)
//! ```
//!
//! ## Sources & attribution
//!
//! - G. Rill, *Road Vehicle Dynamics: Fundamentals and Modeling* (CRC Press,
//!   2012), and *"An Engineer's Guess on Tyre Model Parameter Made Possible
//!   with TMeasy"*: the TMeasy model, first-order tread dynamics, pneumatic
//!   trail, and sizing from sidewall dimensions and load rating.
//! - Project Chrono's `ChTMeasyTire` (Rainer Gericke; Copyright (c) 2023
//!   projectchrono.org, BSD-3-Clause license — see `NOTICE`): combined-slip
//!   characteristic, quadratic/linear load interpolation, and passenger-car
//!   parameter guess (`GuessPassCar70Par`).
//! - H. B. Pacejka, *Tire and Vehicle Dynamics*, 3rd ed., ch. 7: relaxation
//!   lengths.
//! - J. Y. Wong, *Theory of Ground Vehicles*: speed-dependent rolling
//!   resistance rise for radial tyres.

#[cfg(any(feature = "harness", test))]
pub mod harness;

/// Standard gravitational acceleration (m/s²), used to convert tyre load
/// ratings in kg to nominal vertical load in newtons.
pub const GRAVITY: f64 = 9.81;

/// Added to the rolling speed under every slip (m/s) so slip stays finite at a
/// standstill. Kept small (`1e-4`, vs Chrono's `0.01`) so a parked tyre on a
/// 20 % slope creeps by less than a millimetre rather than drifting.
pub const V_NUM: f64 = 1e-4;

/// Below this ground speed (m/s) the tread's standstill damping fades in,
/// matching Chrono's standstill damping blend below 3 m/s.
const STANDSTILL: f64 = 3.0;

/// One axis's steady-state TMeasy characteristic at a single vertical load.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Curve {
    /// Initial slope at zero slip (N per unit slip).
    pub df0: f64,
    /// Peak force (N).
    pub fm: f64,
    /// Slip at which the peak force occurs.
    pub sm: f64,
    /// Fully sliding force (N).
    pub fs: f64,
    /// Slip at which full sliding begins.
    pub ss: f64,
}

/// Complete physical specification of a tyre.
#[derive(Clone, Debug, PartialEq)]
pub struct TyreSpec {
    /// Unloaded outer radius (m).
    pub radius: f64,
    /// Section width (m).
    pub width: f64,
    /// Nominal vertical load, half the tyre's load rating (N).
    pub nominal: f64,
    /// Longitudinal curves at `[1× nominal, 2× nominal]` load.
    pub along: [Curve; 2],
    /// Lateral curves at `[1× nominal, 2× nominal]` load.
    pub across: [Curve; 2],
    /// Relaxation lengths `[longitudinal, lateral]` (m): distance rolled for a
    /// step in slip to build ~63 % of its steady force.
    pub relaxation: [f64; 2],
    /// Rolling tread damping (N·s/m).
    pub damping: f64,
    /// Extra standstill tread damping (N·s/m), fading out linearly by 3 m/s.
    pub damping_still: f64,
    /// Base rolling-resistance coefficient (drag / vertical load).
    pub rolling: f64,
    /// Quadratic speed rise in rolling resistance (s²/m²).
    pub rolling_rise: f64,
    /// Vertical sidewall stiffness (N/m), used to estimate contact patch length.
    pub vertical: f64,
    /// Rill's pneumatic trail parameters `[n0, s0, se]`: fraction of contact
    /// patch length at zero slip (`n0`), zero-crossing lateral slip (`s0`), and
    /// slip where trail returns to zero (`se`).
    pub trail: [f64; 3],
}

impl TyreSpec {
    /// Estimate a passenger-car tyre from its sidewall dimensions and load
    /// rating using Rill's engineer's guess (following Chrono's
    /// `GuessPassCar70Par`), on dry asphalt at rated inflation pressure.
    ///
    /// - `width`: section width (m), e.g. `0.275` for a 275-section tyre.
    /// - `ratio`: aspect ratio (unitless), e.g. `0.35` for a 35-series tyre.
    /// - `rim`: rim diameter (m), e.g. `20.0 * 0.0254` for a 20-inch wheel.
    /// - `rating_kg`: load rating from the tyre's load index (kg), e.g. `850.0`
    ///   for load index 102.
    pub fn passenger_car(width: f64, ratio: f64, rim: f64, rating_kg: f64) -> Self {
        let pn = 0.5 * rating_kg * GRAVITY;
        let curve = |df0: f64, fm: f64, sm: f64, fs: f64, ss: f64, load: f64| Curve {
            df0: df0 * load,
            fm: fm * load,
            sm,
            fs: fs * load,
            ss,
        };
        Self {
            radius: rim / 2.0 + width * ratio,
            width,
            nominal: pn,
            along: [
                curve(18.3741, 1.1292, 0.13913, 0.80149, 0.66667, pn),
                curve(19.4669, 1.0896, 0.13913, 0.76917, 0.66667, 2.0 * pn),
            ],
            across: [
                curve(15.9826, 1.0009, 0.14852, 0.8336, 0.96524, pn),
                curve(12.8509, 0.91367, 0.18504, 0.77336, 1.0714, 2.0 * pn),
            ],
            // Pacejka (ch. 7): roughly the tyre radius laterally, shorter longitudinally.
            relaxation: [0.15, 0.4],
            damping: 80.0,
            damping_still: 2000.0,
            // Modern low-rolling-resistance radial tyres run ~0.007–0.010.
            rolling: 0.010,
            // Wong (Theory of Ground Vehicles), radial car tyres: 0.40e-7 * (km/h)^2.
            rolling_rise: 0.40e-7 * 3.6 * 3.6,
            // At rated load (2 * nominal) the sidewall deflects ~16 % of its height.
            vertical: 2.0 * pn / (0.16 * width * ratio),
            // Rill's passenger-car pneumatic trail.
            trail: [0.178, 0.20, 0.50],
        }
    }

    /// Return a copy of this tyre with each curve field `[df0, fm, sm, fs, ss]`
    /// scaled by `along` longitudinally and `across` laterally (useful for
    /// vintage, softer, or track-compound tyres).
    ///
    /// Note that lowering `df0` without raising `sm` may clamp `df0` up to
    /// `2 * fm / sm` inside [`characteristic`].
    #[must_use]
    pub fn times(mut self, along: [f64; 5], across: [f64; 5]) -> Self {
        for (curves, by) in [(&mut self.along, along), (&mut self.across, across)] {
            for c in curves {
                *c = Curve {
                    df0: c.df0 * by[0],
                    fm: c.fm * by[1],
                    sm: c.sm * by[2],
                    fs: c.fs * by[3],
                    ss: c.ss * by[4],
                };
            }
        }
        self
    }

    /// Pneumatic trail (m): how far behind the contact patch centre the lateral
    /// force acts under vertical `load` (N) at lateral slip `sy`.
    ///
    /// Together with mechanical caster trail, this produces self-aligning
    /// torque about the kingpin.
    pub fn pneumatic_trail(&self, load: f64, sy: f64) -> f64 {
        let [n0, s0, se] = self.trail;
        if load <= 0.0 || !load.is_finite() || self.vertical <= 0.0 || s0 <= 0.0 || se <= 0.0 {
            return 0.0;
        }
        // Contact patch length: chord of the tyre circle at static deflection.
        let length = (8.0 * self.radius.max(0.0) * load / self.vertical).sqrt();
        let (s, w) = (sy.abs(), s0 / se);
        let share = if s <= s0 {
            let x = s / s0;
            n0 * ((1.0 - w) * (1.0 - x) + w * (1.0 - (3.0 - 2.0 * x) * x * x))
        } else if s <= se {
            -n0 * (1.0 - w) * (s - s0) / s0 * ((se - s) / (se - s0)).powi(2)
        } else {
            0.0
        };
        share * length
    }

    /// Self-aligning torque about the steering axis (N·m, left positive) given
    /// vertical `load` (N), lateral slip `sy`, lateral road force `fy` (N, left
    /// positive), and mechanical `caster_trail` (m).
    pub fn aligning_torque(&self, load: f64, sy: f64, fy: f64, caster_trail: f64) -> f64 {
        -(caster_trail + self.pneumatic_trail(load, sy)) * fy
    }

    /// Rolling-resistance retarding torque about the wheel axle (N·m, opposing
    /// positive `spin_rad_s`), smoothed through standstill with `tanh`.
    ///
    /// - `load`: vertical normal load on the tyre (N).
    /// - `rolling_speed`: wheel rolling speed `spin_rad_s * radius` (m/s).
    /// - `radius`: rolling radius (m).
    /// - `spin_rad_s`: wheel spin angular velocity (rad/s, forward positive).
    pub fn rolling_resistance(&self, load: f64, rolling_speed: f64, radius: f64, spin_rad_s: f64) -> f64 {
        -(self.rolling + self.rolling_rise * rolling_speed * rolling_speed) * load.max(0.0) * radius * spin_rad_s.tanh()
    }

    /// Effective tread stiffness `[longitudinal, lateral]` (N/m) at vertical
    /// `load` (N), yielding the configured relaxation lengths.
    pub fn tread_stiffness(&self, load: f64) -> [f64; 2] {
        let [x, y] = self.at(load);
        [(x.df0 / self.relaxation[0]).max(1.0), (y.df0 / self.relaxation[1]).max(1.0)]
    }

    /// Longitudinal and lateral TMeasy curves interpolated to vertical `load`
    /// (N), clamped to `0..=3.5× nominal`.
    ///
    /// Force parameters (`df0`, `fm`, `fs`) follow a parabola through zero
    /// (capturing realistic tyre load sensitivity), while slip parameters
    /// (`sm`, `ss`) interpolate linearly (Chrono's `InterpQ` and `InterpL`).
    pub fn at(&self, load: f64) -> [Curve; 2] {
        let q = if self.nominal > 0.0 && load > 0.0 {
            (load / self.nominal).clamp(0.0, 3.5)
        } else {
            0.0
        };
        let quad = |a: f64, b: f64| (q * (2.0 * a - 0.5 * b - (a - 0.5 * b) * q)).max(0.0);
        let line = |a: f64, b: f64| (a + (b - a) * (q - 1.0)).max(0.0);
        let one = |[a, b]: [Curve; 2]| Curve {
            df0: quad(a.df0, b.df0),
            fm: quad(a.fm, b.fm),
            sm: line(a.sm, b.sm),
            fs: quad(a.fs, b.fs),
            ss: line(a.ss, b.ss),
        };
        [one(self.along), one(self.across)]
    }

    /// Steady-state combined force `[along, across]` (N) at slips `s`
    /// `[longitudinal, lateral]` under vertical `load` (N) on a surface with
    /// relative friction `grip` (`1.0` = dry asphalt), together with the peak
    /// combined force available in that slip direction (N).
    ///
    /// Uses Chrono's unnormalized combined-slip ellipse (`hypot(sx, sy)`), so
    /// the combined force vector aligns with the slip vector `s` and matches
    /// the pure longitudinal/lateral curves on either axis.
    pub fn steady(&self, load: f64, s: [f64; 2], grip: f64) -> ([f64; 2], f64) {
        let ([_, fos], fm) = self.combined(load, s, grip);
        ([fos * s[0], fos * s[1]], fm)
    }

    /// Combined force, secant `f / s`, and directional peak force (following
    /// Chrono's `tmxy_combined`).
    fn combined(&self, load: f64, slip: [f64; 2], grip: f64) -> ([f64; 2], f64) {
        let [along, across] = self.at(load);
        let total = slip[0].hypot(slip[1]);
        let (cos_a, sin_a) = if total > 0.0 {
            (slip[0] / total, slip[1] / total)
        } else {
            (0.5_f64.sqrt(), 0.5_f64.sqrt())
        };
        let mu = grip.max(0.0);
        let curve = Curve {
            df0: (along.df0 * cos_a).hypot(across.df0 * sin_a),
            fm: mu * (along.fm * cos_a).hypot(across.fm * sin_a),
            sm: mu * (along.sm * cos_a).hypot(across.sm * sin_a),
            fs: mu * (along.fs * cos_a).hypot(across.fs * sin_a),
            ss: mu * (along.ss * cos_a).hypot(across.ss * sin_a),
        };
        (characteristic(total, curve), curve.fm)
    }
}

/// Evaluate TMeasy's generalized one-axis characteristic at non-negative slip
/// `s`, returning `[force, force_over_slip]` (where the second entry is the
/// secant `f / s`, equal to `df0` at `s == 0`).
///
/// Follows Chrono's `tmxy_combined`: a rational rise up to `(sm, fm)`, two
/// matched parabolas down to `(ss, fs)` (or a smooth cubic step when the
/// inflection falls past `ss`), and constant `fs` beyond `ss`.
pub fn characteristic(s: f64, k: Curve) -> [f64; 2] {
    let Curve { df0, fm, sm, fs, ss } = k;
    let df0 = if sm > 0.0 { (2.0 * fm / sm).max(df0) } else { 0.0 };
    if df0 <= 0.0 || fm <= 0.0 {
        return [0.0, 0.0];
    }
    if s <= 0.0 {
        return [0.0, df0];
    }
    if s < sm {
        let p = df0 * sm / fm - 2.0;
        let sn = s / sm;
        let dn = 1.0 + (sn + p) * sn;
        return [df0 * sm * sn / dn, df0 / dn];
    }
    if s >= ss {
        return [fs, fs / s];
    }
    let a = (fm / sm).powi(2) / (df0 * sm);
    let star = sm + (fm - fs) / (a * (ss - sm));
    let f = if star <= ss {
        if s <= star {
            fm - a * (s - sm).powi(2)
        } else {
            let b = a * (star - sm) / (ss - star);
            fs + b * (ss - s).powi(2)
        }
    } else {
        let sn = (s - sm) / (ss - sm);
        fm - (fm - fs) * sn * sn * (3.0 - 2.0 * sn)
    };
    [f, f / s]
}

/// First-order dynamic tread state: longitudinal and lateral contact-patch
/// deflection `[along, across]` (m) relative to the rim.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Tread {
    give: [f64; 2],
}

impl Tread {
    /// Create a relaxed tread with zero deflection.
    pub const fn new() -> Self {
        Self { give: [0.0; 2] }
    }

    /// Current contact-patch deflection `[along, across]` (m).
    pub const fn give(&self) -> [f64; 2] {
        self.give
    }

    /// Advance the tread by `dt` seconds and return the road's push on the
    /// wheel `[along, across]` (N) using Rill's first-order dynamic tyre model.
    ///
    /// - `spec`: tyre specification.
    /// - `load`: vertical normal force between tyre and road (N); `<= 0` resets
    ///   the tread and returns `[0.0, 0.0]`.
    /// - `ground`: wheel-centre velocity expressed in the contact-patch frame
    ///   `[along, across]` (m/s, forward/left positive).
    /// - `rolling`: wheel spin angular velocity multiplied by rolling radius
    ///   (m/s, forward positive). Longitudinal slip velocity is
    ///   `ground[0] - rolling`.
    /// - `grip`: surface friction multiplier (`1.0` = dry asphalt).
    /// - `dt`: integration timestep (s).
    ///
    /// Internally solves `c * e + d * e' = -k * (slip + e')` with exact
    /// exponential update of `e` before evaluating the force, preventing
    /// low-speed spin oscillation down to walking pace and standstill.
    pub fn force(&mut self, spec: &TyreSpec, load: f64, ground: [f64; 2], rolling: f64, grip: f64, dt: f64) -> [f64; 2] {
        if load <= 0.0 || !load.is_finite() {
            self.give = [0.0; 2];
            return [0.0; 2];
        }
        let dt = dt.max(0.0);
        let slip = [ground[0] - rolling, ground[1]];
        let under = rolling.abs() + V_NUM;
        let slip_ratio = [-slip[0] / under, -slip[1] / under];
        let ([_, fos], peak) = spec.combined(load, slip_ratio, grip);
        let slope = fos / under;
        let still = (1.0 - ground[0].hypot(ground[1]) / STANDSTILL).clamp(0.0, 1.0);
        let damp = (spec.damping + spec.damping_still * still).max(0.0);
        let stiff = spec.tread_stiffness(load);
        let total_damp = damp + slope;
        let mut force = [0.0; 2];
        if total_damp > 0.0 {
            for (i, c) in stiff.into_iter().enumerate() {
                // Advance deflection exactly over `dt` before reading the force;
                // reading first and stepping after causes spin ringing at ~10 km/h.
                let settled = -slope * slip[i] / c;
                let defl = settled + (self.give[i] - settled) * (-dt * c / total_damp).exp();
                self.give[i] = defl;
                let rate = -(slope * slip[i] + c * defl) / total_damp;
                force[i] = c * defl + damp * rate;
            }
        } else {
            self.give = [0.0; 2];
        }
        // The contact patch slides before tread tension exceeds the peak grip.
        let most = peak.max(0.0);
        let total = force[0].hypot(force[1]);
        if total > most {
            force = force.map(|v| v * most / total);
        }
        let held = [0, 1].map(|i| self.give[i] * stiff[i]);
        let pushed = held[0].hypot(held[1]);
        if pushed > most {
            self.give = self.give.map(|v| v * most / pushed);
        }
        force
    }

    /// Relax the tread completely (e.g. when the wheel leaves the ground).
    pub fn reset(&mut self) {
        self.give = [0.0; 2];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 275/35 R20 passenger tyre, load index 102 (850 kg).
    fn sample_tyre() -> TyreSpec {
        TyreSpec::passenger_car(0.275, 0.35, 20.0 * 0.0254, 850.0)
    }

    #[test]
    fn the_curve_rises_to_its_peak_and_falls_to_sliding() {
        let k = Curve { df0: 40_000.0, fm: 2_000.0, sm: 0.15, fs: 1_700.0, ss: 0.9 };
        let f = |s: f64| characteristic(s, k)[0];
        assert!((f(1e-4) / 1e-4 - 40_000.0).abs() < 400.0);
        assert!((f(0.15) - 2_000.0).abs() < 1e-6);
        assert!(f(0.14) < 2_000.0 && f(0.16) < 2_000.0);
        assert!((f(0.9) - 1_700.0).abs() < 1.0 && (f(2.0) - 1_700.0).abs() < 1e-9);
        let mut last = 0.0;
        for i in 1..=150 {
            let s = f64::from(i) * 0.001;
            assert!(f(s) >= last && f(s) <= 2_000.0 + 1e-9);
            last = f(s);
        }
        for i in 150..900 {
            let s = f64::from(i) * 0.001;
            assert!(f(s + 0.001) <= f(s) + 1e-9);
        }
    }

    #[test]
    fn a_light_tyre_grips_harder_for_its_load() {
        let t = sample_tyre();
        let mu = |load: f64| t.at(load)[1].fm / load;
        assert!((mu(t.nominal) - 1.0009).abs() < 1e-9);
        assert!((mu(2.0 * t.nominal) - 0.91367).abs() < 1e-9);
        assert!(mu(t.nominal / 2.0) > mu(t.nominal));
        let load = 1_800.0;
        let per_degree = t.steady(load, [0.0, 1_f64.to_radians().tan()], 1.0).0[1];
        assert!((300.0..900.0).contains(&per_degree));
    }

    #[test]
    fn the_tread_settles_on_the_curve_whatever_the_speed() {
        let t = sample_tyre();
        let load = 1_800.0;
        for kmh in [10.0, 100.0, 300.0] {
            let v = kmh / 3.6;
            for deg in [0.5_f64, 2.0, 6.0, 20.0] {
                let a = deg.to_radians();
                let mut tread = Tread::default();
                let mut f = [0.0; 2];
                for _ in 0..5_000 {
                    f = tread.force(&t, load, [v * a.cos(), -v * a.sin()], v * a.cos(), 1.0, 0.002);
                }
                let want = t.steady(load, [0.0, a.tan()], 1.0).0[1];
                assert!(
                    (f[1] - want).abs() < 0.01 * want,
                    "{kmh} km/h, {deg} deg: got {:.0} N, steady curve says {want:.0}",
                    f[1]
                );
            }
        }
    }

    #[test]
    fn the_tread_lags_by_its_relaxation_length() {
        let t = sample_tyre();
        let load = 1_800.0;
        let a = 1_f64.to_radians();
        for kmh in [36.0, 108.0, 288.0] {
            let v = kmh / 3.6;
            let mut tread = Tread::default();
            let want = t.steady(load, [0.0, a.tan()], 1.0).0[1];
            let dt = 0.0002;
            let mut rolled = 0.0;
            while tread.force(&t, load, [v * a.cos(), -v * a.sin()], v * a.cos(), 1.0, dt)[1] < 0.632 * want {
                rolled += v * dt;
            }
            assert!((0.3..0.6).contains(&rolled), "{kmh} km/h: {rolled:.2} m");
        }
    }

    #[test]
    fn pneumatic_trail_falls_to_zero_at_high_slip() {
        let t = sample_tyre();
        let load = 3_500.0;
        let zero = t.pneumatic_trail(load, 0.0);
        let mid = t.pneumatic_trail(load, 0.12);
        let peak = t.pneumatic_trail(load, 0.20);
        let slide = t.pneumatic_trail(load, 0.60);
        assert!(zero > 0.01 && mid < zero && mid > 0.0);
        assert!(peak.abs() < 1e-9);
        assert!(slide.abs() < 1e-12);
        let sat = t.aligning_torque(load, 0.05, 1_500.0, 0.025);
        assert!(sat < 0.0, "positive lateral force restores steering back toward zero");
    }

    #[test]
    fn times_scales_all_curve_parameters() {
        let base = sample_tyre();
        let vintage = base.clone().times([0.8, 0.75, 1.2, 0.75, 1.1], [0.7, 0.75, 1.25, 0.75, 1.1]);
        assert!((vintage.across[0].fm / base.across[0].fm - 0.75).abs() < 1e-12);
        assert!((vintage.along[1].sm / base.along[1].sm - 1.2).abs() < 1e-12);
    }

    #[test]
    fn combined_slip_shares_available_grip() {
        let t = sample_tyre();
        let load = 3_500.0;
        let pure_lat = t.steady(load, [0.0, 0.15], 1.0).0[1];
        let (comb, peak) = t.steady(load, [-0.15, 0.15], 1.0);
        assert!(comb[0] < 0.0 && comb[1] > 0.0);
        assert!(comb[1] < pure_lat, "braking while cornering must reduce lateral force");
        assert!(comb[0].hypot(comb[1]) <= peak + 1e-9);
    }

    #[test]
    fn surface_grip_scales_forces_and_zero_grip_is_finite() {
        let t = sample_tyre();
        let load = 3_500.0;
        let dry = t.steady(load, [0.0, 0.15], 1.0).1;
        let wet = t.steady(load, [0.0, 0.15], 0.6).1;
        assert!((wet / dry - 0.6).abs() < 1e-12);

        let mut dry_spec = t.clone();
        dry_spec.damping = 0.0;
        dry_spec.damping_still = 0.0;
        let mut tread = Tread::new();
        let _ = tread.force(&t, load, [20.0, -1.0], 20.0, 1.0, 0.002);
        assert!(tread.give()[1].abs() > 0.0);
        let ice = tread.force(&dry_spec, load, [20.0, -1.0], 20.0, 0.0, 0.002);
        assert!(ice[0].abs() < 1e-15 && ice[1].abs() < 1e-15);
        assert!(tread.give()[0].abs() < 1e-15 && tread.give()[1].abs() < 1e-15);
    }

    #[test]
    fn unloaded_and_reset_clear_tread_without_nan() {
        let t = sample_tyre();
        let mut tread = Tread::new();
        let _ = tread.force(&t, 3_500.0, [20.0, -1.0], 20.0, 1.0, 0.002);
        assert!(tread.give()[1].abs() > 0.0);
        tread.reset();
        assert!(tread.give()[0].abs() < 1e-15 && tread.give()[1].abs() < 1e-15);

        let _ = tread.force(&t, 3_500.0, [20.0, -1.0], 20.0, 1.0, 0.002);
        let f = tread.force(&t, 0.0, [20.0, -1.0], 20.0, 1.0, 0.002);
        assert!(f[0].abs() < 1e-15 && f[1].abs() < 1e-15);
        assert!(tread.give()[0].abs() < 1e-15 && tread.give()[1].abs() < 1e-15);

        let _ = tread.force(&t, 3_500.0, [20.0, -1.0], 20.0, 1.0, 0.002);
        let f = tread.force(&t, f64::NAN, [20.0, -1.0], 20.0, 1.0, 0.002);
        assert!(f[0].abs() < 1e-15 && f[1].abs() < 1e-15);
        assert!(tread.give()[0].abs() < 1e-15 && tread.give()[1].abs() < 1e-15);
    }

    #[test]
    fn locked_wheel_skid_and_reverse_behave_physically() {
        let t = sample_tyre();
        let load = 3_500.0;
        let slide_x = t.at(load)[0].fs;

        let mut tread = Tread::new();
        let mut f = [0.0; 2];
        for _ in 0..500 {
            f = tread.force(&t, load, [30.0, 0.0], 0.0, 1.0, 0.002);
        }
        assert!((f[0] + slide_x).abs() < 1.0, "locked wheel should brake at -fs: got {}, want {}", f[0], -slide_x);

        let mut rev = Tread::new();
        for _ in 0..2_000 {
            f = rev.force(&t, load, [-10.0, 0.5], -10.0, 1.0, 0.002);
        }
        assert!(f[1] < -500.0, "positive lateral velocity in reverse should yield negative lateral force: {}", f[1]);
    }

    #[test]
    fn characteristic_handles_cubic_fallback_and_degenerate_ss() {
        // Narrow post-peak region where parabolic inflection falls past `ss` (cubic fallback).
        let cubic = Curve { df0: 80_000.0, fm: 2_000.0, sm: 0.15, fs: 1_000.0, ss: 0.25 };
        let mid = characteristic(0.20, cubic)[0];
        assert!(mid.is_finite() && mid > 1_000.0 && mid < 2_000.0);
        assert!((characteristic(0.15, cubic)[0] - 2_000.0).abs() < 1e-9);
        assert!((characteristic(0.25, cubic)[0] - 1_000.0).abs() < 1e-9);

        // Degenerate `ss == sm` must not produce NaN at `s == sm`.
        let step = Curve { df0: 40_000.0, fm: 2_000.0, sm: 0.15, fs: 1_500.0, ss: 0.15 };
        let at_peak = characteristic(0.15, step);
        assert!(at_peak[0].is_finite() && at_peak[1].is_finite());
        assert!((at_peak[0] - 1_500.0).abs() < 1e-9);
    }

    #[test]
    fn pneumatic_trail_negative_lobe_symmetry_and_guards() {
        let t = sample_tyre();
        let load = 3_500.0;
        let lobe = t.pneumatic_trail(load, 0.30);
        assert!(lobe < 0.0, "pneumatic trail should go slightly negative between s0 and se: {lobe}");
        assert!((t.pneumatic_trail(load, -0.10) - t.pneumatic_trail(load, 0.10)).abs() < 1e-12);
        assert!(t.pneumatic_trail(0.0, 0.05).abs() < 1e-15);
        assert!(t.pneumatic_trail(f64::NAN, 0.05).abs() < 1e-15);
    }

    #[test]
    fn rolling_resistance_opposes_spin_and_grows_with_speed() {
        let t = sample_tyre();
        let load = 3_500.0;
        assert!(t.rolling_resistance(load, 0.0, t.radius, 0.0).abs() < 1e-15);
        assert!(t.rolling_resistance(0.0, 30.0, t.radius, 80.0).abs() < 1e-15);
        let slow = t.rolling_resistance(load, 5.0, t.radius, 5.0 / t.radius);
        let fast = t.rolling_resistance(load, 60.0, t.radius, 60.0 / t.radius);
        let rev = t.rolling_resistance(load, -5.0, t.radius, -5.0 / t.radius);
        assert!(slow < 0.0 && fast < slow);
        assert!((rev + slow).abs() < 1e-12);
    }
}
