//! Zero-dependency single-wheel rolling test rig (flat-trac dynamometer).
//!
//! Available under the `harness` feature (and during `cargo test`) so any
//! [`TyreSpec`] can be bench-tested across speeds, slip angles, drive/brake
//! torques, walking pace, and steep parked slopes without pulling in an
//! external rigid-body physics engine.

use crate::{GRAVITY, Tread, TyreSpec, V_NUM};

/// Summary of a steady-state dyno run returned by [`Rig::hold`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HoldResult {
    /// Mean road force `[along, across]` in the wheel frame over the sampling window (N).
    pub force: [f64; 2],
    /// Vertical normal load on the tyre (N).
    pub load: f64,
    /// Steady-state TMeasy curve force at the mean observed slip (N).
    pub steady: [f64; 2],
    /// Peak-to-peak wander of the longitudinal slip ratio during the window.
    pub slip_wander: f64,
}

/// A single wheel mounted on a carriage that translates along `x` (held at a
/// constant belt speed or running free) and optionally laterally along `y`,
/// with a spinning wheel hub of realistic rotational inertia and damping.
#[derive(Clone, Debug, PartialEq)]
pub struct Rig {
    /// Tyre specification under test.
    pub spec: TyreSpec,
    /// Dynamic tread state.
    pub tread: Tread,
    /// Sprung carriage mass above the wheel (kg).
    pub carriage_mass: f64,
    /// Wheel assembly mass (kg).
    pub wheel_mass: f64,
    /// Rolling radius (m).
    pub radius: f64,
    /// Wheel rotational inertia about its spin axis (kg·m²).
    pub spin_inertia: f64,
    /// Viscous damping on the wheel spin bearing or brake (N·m·s/rad).
    pub spin_damping: f64,
    /// Yaw angle of the wheel plane relative to the carriage's `+x` travel axis (rad, left positive).
    pub yaw: f64,
    /// Whether the carriage is free to translate laterally along `y`.
    pub free_y: bool,
    /// Surface friction multiplier (`1.0` = dry asphalt).
    pub grip: f64,
    /// Integration timestep (s).
    pub dt: f64,
    /// Carriage position `[x, y]` in world coordinates (m).
    pub pos: [f64; 2],
    /// Carriage velocity `[vx, vy]` in world coordinates (m/s).
    pub vel: [f64; 2],
    /// Wheel spin angular velocity (rad/s, forward positive).
    pub spin: f64,
}

impl Rig {
    /// Build a test rig with a standard passenger-wheel mass (18 kg), default
    /// `0.002 s` step, and `0.1 N·m·s/rad` bearing damping.
    ///
    /// - `spec`: tyre under test (its unloaded `radius` is used as rolling radius).
    /// - `carriage_mass`: sprung mass over this corner (kg).
    /// - `angle_deg`: wheel yaw angle relative to `+x` travel (degrees, left positive).
    /// - `free_y`: whether the carriage can slide sideways (`y`).
    pub fn new(spec: TyreSpec, carriage_mass: f64, angle_deg: f64, free_y: bool) -> Self {
        Self::with_wheel(spec, carriage_mass, angle_deg, free_y, 18.0)
    }

    /// Build a test rig with an explicit wheel mass (kg); spin inertia defaults
    /// to a solid cylinder `0.5 * m * r²`.
    pub fn with_wheel(spec: TyreSpec, carriage_mass: f64, angle_deg: f64, free_y: bool, wheel_mass: f64) -> Self {
        let radius = spec.radius;
        Self {
            spec,
            tread: Tread::default(),
            carriage_mass,
            wheel_mass,
            radius,
            spin_inertia: 0.5 * wheel_mass * radius * radius,
            spin_damping: 0.1,
            yaw: angle_deg.to_radians(),
            free_y,
            grip: 1.0,
            dt: 0.002,
            pos: [0.0; 2],
            vel: [0.0; 2],
            spin: 0.0,
        }
    }

    /// Total vertical load on the contact patch (N).
    pub fn load(&self) -> f64 {
        (self.carriage_mass + self.wheel_mass) * GRAVITY
    }

    /// Initialise carriage forward speed (`m/s`) and matching free-rolling spin.
    pub fn roll(&mut self, speed: f64) {
        self.vel = [speed, 0.0];
        self.spin = speed * self.yaw.cos() / self.radius;
    }

    /// Advance the rig by one timestep `self.dt`.
    ///
    /// - `held_vx`: if `Some(v)`, lock the carriage's `x` velocity to `v` (dyno belt).
    /// - `drive_torque`: torque applied to the wheel spin axis (N·m, forward positive).
    /// - `push`: external world-frame force `[fx, fy]` on the carriage (N).
    ///
    /// Returns the road force `[along, across]` in the wheel frame (N).
    pub fn step(&mut self, held_vx: Option<f64>, drive_torque: f64, push: [f64; 2]) -> [f64; 2] {
        if let Some(v) = held_vx {
            self.vel[0] = v;
        }
        if !self.free_y {
            self.vel[1] = 0.0;
        }
        let (c, s) = (self.yaw.cos(), self.yaw.sin());
        // World velocity projected into the wheel's [along, across] frame.
        let ground = [self.vel[0] * c + self.vel[1] * s, -self.vel[0] * s + self.vel[1] * c];
        let load = self.load();
        let rolling = self.spin * self.radius;
        let f = self.tread.force(&self.spec, load, ground, rolling, self.grip, self.dt);

        // Spin update with implicit bearing/brake damping so arbitrarily stiff
        // parking-brake damping stays unconditionally stable at `dt = 2 ms`.
        let resist = self.spec.rolling_resistance(load, rolling, self.radius, self.spin);
        let net_torque = drive_torque + resist - f[0] * self.radius;
        let denom = 1.0 + self.dt * self.spin_damping / self.spin_inertia;
        self.spin = (self.spin + self.dt * net_torque / self.spin_inertia) / denom;

        // World-frame road reaction force on the carriage.
        let world_x = f[0] * c - f[1] * s + push[0];
        let world_y = f[0] * s + f[1] * c + push[1];
        let total_mass = self.carriage_mass + self.wheel_mass;
        if held_vx.is_none() {
            self.vel[0] += self.dt * world_x / total_mass;
        }
        if self.free_y {
            self.vel[1] += self.dt * world_y / total_mass;
        }
        self.pos[0] += self.dt * self.vel[0];
        self.pos[1] += self.dt * self.vel[1];
        f
    }

    /// Hold the carriage at `speed` (m/s) with `drive_torque` (N·m) for
    /// `seconds`, averaging force and slip over the final 1.0 second.
    pub fn hold(&mut self, speed: f64, drive_torque: f64, seconds: f64) -> HoldResult {
        let (c, s) = (self.yaw.cos(), self.yaw.sin());
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let steps = (seconds / self.dt).round().max(1.0) as usize;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let window = (1.0 / self.dt).round().max(1.0) as usize;
        let window = window.min(steps);
        let (mut f_sum, mut slip_sum, mut lo, mut hi) = ([0.0; 2], [0.0; 2], f64::MAX, f64::MIN);
        let load = self.load();
        #[allow(clippy::cast_precision_loss)]
        let inv_w = 1.0 / window as f64;
        for i in 0..steps {
            let got = self.step(Some(speed), drive_torque, [0.0; 2]);
            if i + window >= steps {
                let ground = [self.vel[0] * c + self.vel[1] * s, -self.vel[0] * s + self.vel[1] * c];
                let rolling = self.spin * self.radius;
                let under = rolling.abs() + V_NUM;
                let here = [-(ground[0] - rolling) / under, -ground[1] / under];
                for k in 0..2 {
                    f_sum[k] += got[k] * inv_w;
                    slip_sum[k] += here[k] * inv_w;
                }
                lo = lo.min(here[0]);
                hi = hi.max(here[0]);
            }
        }
        let steady = self.spec.steady(load, slip_sum, self.grip).0;
        HoldResult { force: f_sum, load, steady, slip_wander: hi - lo }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn passenger_front() -> TyreSpec {
        TyreSpec::passenger_car(0.275, 0.35, 20.0 * 0.0254, 850.0)
    }

    #[test]
    fn on_the_rig_a_slip_angle_is_a_slip_angle() {
        let spec = passenger_front();
        let mut forces = Vec::new();
        for kmh in [10.0, 100.0, 300.0] {
            for angle in [2.0, 8.0] {
                let v = kmh / 3.6;
                let mut rig = Rig::new(spec.clone(), 165.0, angle, false);
                rig.roll(v);
                let res = rig.hold(v, 0.0, 4.0);
                assert!(
                    (res.force[1] - res.steady[1]).abs() < 0.02 * res.steady[1],
                    "{kmh} km/h, {angle} deg: {:.0} N vs steady {:.0} N",
                    res.force[1],
                    res.steady[1]
                );
                assert!(res.slip_wander < 1e-3, "{kmh} km/h: slip wandered {:.1e}", res.slip_wander);
                if angle < 3.0 {
                    forces.push(res.force[1]);
                }
            }
        }
        let lo = forces.iter().copied().fold(f64::MAX, f64::min);
        let hi = forces.iter().copied().fold(0.0, f64::max);
        assert!(hi - lo < 0.03 * hi, "2 deg lateral force drifted across speeds: {lo:.0}..{hi:.0} N");
    }

    #[test]
    fn on_the_rig_a_heavy_aircraft_tyre_rolls_true_at_400() {
        // 11-tonne main landing gear tyre at 400 km/h liftoff speed.
        let spec = TyreSpec::passenger_car(0.45, 0.55, 20.0 * 0.0254, 15_000.0);
        let v = 400.0 / 3.6;
        for angle in [0.5, 2.0] {
            let mut rig = Rig::with_wheel(spec.clone(), 11_000.0, angle, false, 95.0);
            rig.roll(v);
            let res = rig.hold(v, 0.0, 4.0);
            assert!(
                (res.force[1] / res.steady[1] - 1.0).abs() < 0.02 && res.slip_wander < 1e-3,
                "{angle} deg: got {:.0} N vs {:.0} N, wander {:.1e}",
                res.force[1],
                res.steady[1],
                res.slip_wander
            );
        }
    }

    #[test]
    fn on_the_rig_a_driven_wheel_pushes_by_its_slip() {
        let spec = passenger_front();
        for kmh in [30.0, 100.0] {
            for share in [0.2, 0.6, -0.4] {
                let v = kmh / 3.6;
                let mut rig = Rig::new(spec.clone(), 165.0, 0.0, false);
                rig.roll(v);
                let torque = share * rig.load() * rig.radius;
                let res = rig.hold(v, torque, 3.0);
                let reacts = (torque - rig.spin_damping * rig.spin) / rig.radius
                    - (rig.spec.rolling + rig.spec.rolling_rise * (rig.spin * rig.radius).powi(2))
                        * rig.load()
                        * rig.spin.tanh();
                assert!(
                    (res.force[0] - reacts).abs() < 0.02 * reacts.abs(),
                    "{kmh} km/h, {share}: {:.0} N vs torque balance {:.0} N",
                    res.force[0],
                    reacts
                );
                assert!(
                    (res.force[0] - res.steady[0]).abs() < 0.03 * res.steady[0].abs(),
                    "{kmh} km/h, {share}: {:.0} N vs steady {:.0} N",
                    res.force[0],
                    res.steady[0]
                );
                assert!(res.slip_wander < 2e-3, "{kmh} km/h, {share}: wandered {:.1e}", res.slip_wander);
            }
        }
    }

    #[test]
    fn on_the_rig_it_rolls_steadily_at_walking_pace() {
        let spec = passenger_front();
        for v in [0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0] {
            let mut rig = Rig::new(spec.clone(), 165.0, 2.0, false);
            rig.roll(v);
            let res = rig.hold(v, 0.0, (3.0 / v).max(4.0));
            assert!(
                (res.force[1] - res.steady[1]).abs() < 0.05 * res.steady[1],
                "{v} m/s: {:.0} N vs steady {:.0} N",
                res.force[1],
                res.steady[1]
            );
            assert!(res.slip_wander < 1e-2, "{v} m/s: wandered {:.1e}", res.slip_wander);
        }
    }

    #[test]
    fn on_the_rig_a_parked_tyre_holds_and_a_shove_slides_it() {
        let spec = passenger_front();
        let mut rig = Rig::new(spec, 165.0, 0.0, true);
        rig.spin_damping = 1e6; // parking brake locked
        let w = rig.load();
        let slope = 0.2 / 1.04_f64.sqrt();
        let run = |rig: &mut Rig, seconds: f64, push: [f64; 2]| {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            for _ in 0..(seconds / rig.dt).round() as usize {
                rig.step(None, 0.0, push);
            }
            rig.pos
        };
        let pull = [slope * w, slope * w];
        let settled = run(&mut rig, 1.0, pull);
        let held = run(&mut rig, 30.0, pull);
        let crept = (held[0] - settled[0]).hypot(held[1] - settled[1]);
        let flat = run(&mut rig, 1.0, [0.0; 2]);
        let later = run(&mut rig, 60.0, [0.0; 2]);
        let wandered = (later[0] - flat[0]).hypot(later[1] - flat[1]);
        assert!(crept < 0.01, "on a 20 % slope it crept {crept:.4} m in 30 s");
        assert!(wandered < 0.000_5, "on the flat it wandered {wandered:.4} m in 60 s");
        let shoved = run(&mut rig, 2.0, [0.0, 1.3 * w]);
        assert!(
            shoved[1] - later[1] > 1.0,
            "shoved at 1.3× weight, it slid only {:.3} m",
            shoved[1] - later[1]
        );
    }

    #[test]
    fn on_the_rig_free_y_tracks_into_the_steered_heading() {
        let spec = passenger_front();
        let v = 20.0;
        let mut rig = Rig::new(spec, 165.0, 4.0, true);
        rig.roll(v);
        let res = rig.hold(v, 0.0, 3.0);
        // With free lateral motion the carriage drifts along the wheel heading so lateral slip vanishes.
        assert!(res.force[1].abs() < 20.0, "expected settled free-y lateral force near 0, got {:.1} N", res.force[1]);
        assert!(res.steady[1].abs() < 20.0, "expected steady lateral force near 0, got {:.1} N", res.steady[1]);
    }
}
