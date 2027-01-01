use crate::integrators::integrator_trait::Integrator;
use crate::integrators::tolerances::{DefaultTolerances, Tolerances};
use crate::ode_state::ode_state_trait::OdeState;
use std::marker::PhantomData;

/// Safety factor applied to the optimal step size.
const SAFETY: f64 = 0.9;

/// Minimum factor by which the step size can change after an attempted step.
const MIN_FACTOR: f64 = 0.2;

/// Maximum factor by which the step size can change after an attempted step.
const MAX_FACTOR: f64 = 5.0;

/// Dormand-Prince fifth-order method with an embedded fourth-order error estimate and adaptive step
/// size control.
///
/// When used with [`solve_ivp`](crate::solve_ivp()), the time step passed to the solver is only the
/// initial step size. Afterwards, the step size is adjusted to satisfy the error tolerances.
///
/// # Type Parameters
///
/// * `Tol` - Error tolerances (any type implementing the [`Tolerances`] trait). Defaults to
///   [`DefaultTolerances`].
///
/// # Note
///
/// Each step requires 7 evaluations of `f(t,y)`, plus 6 more for every rejected step size.
/// [`Integrator::propagate`] takes a single fifth-order step of a fixed size, without any error
/// control.
///
/// # References
///
/// * \[1\] <https://en.wikipedia.org/wiki/Dormand%E2%80%93Prince_method>
///
/// # Example
///
/// ```
/// use numtest::*;
///
/// use numint::{RK45, solve_ivp};
///
/// // Solve dy/dt = -y with y(0) = 1, using an initial step size of 0.1.
/// let f = |_t: f64, y: &f64| -y;
/// let sol = solve_ivp::<f64, RK45>(&f, 0.0, &1.0, 2.0, 0.1, None);
///
/// // The solution ends exactly at the final time.
/// assert_eq!(*sol.t.last().unwrap(), 2.0);
///
/// // Check the final state against the analytical solution, y(t) = e⁻ᵗ.
/// assert_equal_to_decimal!(*sol.y.last().unwrap(), (-2.0_f64).exp(), 3);
/// ```
pub struct RK45<Tol: Tolerances = DefaultTolerances>(PhantomData<Tol>);

impl<T: OdeState, Tol: Tolerances> Integrator<T> for RK45<Tol> {
    const IS_ADAPTIVE: bool = true;

    fn propagate(f: &impl Fn(f64, &T) -> T, t: f64, h: f64, y: &mut T) {
        *y = stages(f, t, h, y, &f(t, y)).0;
    }

    fn propagate_adaptive(f: &impl Fn(f64, &T) -> T, t: f64, mut h: f64, y: &mut T) -> (f64, f64) {
        // k₁ = f(tₙ, yₙ), which does not depend on the step size.
        let k1 = f(t, y);

        // Maximum factor by which the step size can grow.
        let mut max_factor = MAX_FACTOR;

        loop {
            // Attempt a step with the current step size.
            let (y_next, [k3, k4, k5, k6]) = stages(f, t, h, y, &k1);

            // k₇ = f(tₙ + h, yₙ₊₁)
            let k7 = f(t + h, &y_next);

            // Estimate the local error as the difference between the 5th and 4th-order solutions.
            let error = k1
                .mul(71.0 / 57600.0)
                .sub(&k3.mul(71.0 / 16695.0))
                .add(&k4.mul(71.0 / 1920.0))
                .sub(&k5.mul(17253.0 / 339_200.0))
                .add(&k6.mul(22.0 / 525.0))
                .sub(&k7.mul(1.0 / 40.0))
                .mul(h);

            // Error relative to the tolerances.
            let norm = error_norm::<T, Tol>(&error, y, &y_next);

            // Factor by which to scale the step size.
            //  --> Note that f64::max ignores NaNs, so the step size shrinks if the norm is NaN.
            let factor = (SAFETY * norm.powf(-0.2)).max(MIN_FACTOR).min(max_factor);

            // Accept the step if the error is within the tolerances.
            if norm <= 1.0 {
                *y = y_next;
                return (h, h * factor);
            }

            // Otherwise, retry with a smaller step, and don't let the step size grow right after.
            h *= factor;
            max_factor = 1.0;
            assert!(
                t + h != t,
                "The step size required to satisfy the error tolerances is too small."
            );
        }
    }
}

/// Evaluate the stages of the Dormand-Prince method.
///
/// # Arguments
///
/// * `f` - Function defining the ordinary differential equation, `dy/dt = f(t,y)`.
/// * `t` - Current sample time.
/// * `h` - Step size.
/// * `y` - Current state.
/// * `k1` - First stage, `f(t,y)`.
///
/// # Returns
///
/// * Fifth-order solution at `t + h`.
/// * Stages `k₃`, `k₄`, `k₅`, and `k₆` (`k₂` does not contribute to the error estimate).
fn stages<T: OdeState>(f: &impl Fn(f64, &T) -> T, t: f64, h: f64, y: &T, k1: &T) -> (T, [T; 4]) {
    // k₂ = f(tₙ + (h/5), yₙ + (hk₁/5))
    let k2 = f(t + h / 5.0, &y.add(&k1.mul(h / 5.0)));

    // k₃ = f(tₙ + (3h/10), yₙ + h((3/40)k₁ + (9/40)k₂))
    let k3 = f(
        t + 3.0 * h / 10.0,
        &y.add(&k1.mul(3.0 / 40.0).add(&k2.mul(9.0 / 40.0)).mul(h)),
    );

    // k₄ = f(tₙ + (4h/5), yₙ + h((44/45)k₁ - (56/15)k₂ + (32/9)k₃))
    let k4 = f(
        t + 4.0 * h / 5.0,
        &y.add(
            &k1.mul(44.0 / 45.0)
                .sub(&k2.mul(56.0 / 15.0))
                .add(&k3.mul(32.0 / 9.0))
                .mul(h),
        ),
    );

    // k₅ = f(tₙ + (8h/9),
    //        yₙ + h((19372/6561)k₁ - (25360/2187)k₂ + (64448/6561)k₃ - (212/729)k₄))
    let k5 = f(
        t + 8.0 * h / 9.0,
        &y.add(
            &k1.mul(19372.0 / 6561.0)
                .sub(&k2.mul(25360.0 / 2187.0))
                .add(&k3.mul(64448.0 / 6561.0))
                .sub(&k4.mul(212.0 / 729.0))
                .mul(h),
        ),
    );

    // k₆ = f(tₙ + h,
    //        yₙ + h((9017/3168)k₁ - (355/33)k₂ + (46732/5247)k₃ + (49/176)k₄ - (5103/18656)k₅))
    let k6 = f(
        t + h,
        &y.add(
            &k1.mul(9017.0 / 3168.0)
                .sub(&k2.mul(355.0 / 33.0))
                .add(&k3.mul(46732.0 / 5247.0))
                .add(&k4.mul(49.0 / 176.0))
                .sub(&k5.mul(5103.0 / 18656.0))
                .mul(h),
        ),
    );

    // yₙ₊₁ = yₙ + h((35/384)k₁ + (500/1113)k₃ + (125/192)k₄ - (2187/6784)k₅ + (11/84)k₆)
    let y_next = y.add(
        &k1.mul(35.0 / 384.0)
            .add(&k3.mul(500.0 / 1113.0))
            .add(&k4.mul(125.0 / 192.0))
            .sub(&k5.mul(2187.0 / 6784.0))
            .add(&k6.mul(11.0 / 84.0))
            .mul(h),
    );

    (y_next, [k3, k4, k5, k6])
}

/// Root-mean-square of the local error, scaled by the error tolerances.
///
/// # Type Parameters
///
/// * `T` - ODE state type (any type implementing the [`OdeState`] trait).
/// * `Tol` - Error tolerances (any type implementing the [`Tolerances`] trait).
///
/// # Arguments
///
/// * `error` - Estimated local error.
/// * `y` - State at the start of the step.
/// * `y_next` - State at the end of the step.
///
/// # Returns
///
/// Scaled error norm. The error is within the tolerances if this is at most 1.
fn error_norm<T: OdeState, Tol: Tolerances>(error: &T, y: &T, y_next: &T) -> f64 {
    // Sum of the squared, scaled errors.
    let mut sum = 0.0;

    // Number of state variables.
    let mut n = 0.0_f64;

    for index in error.state_indices() {
        // Magnitude of the state variable over the step.
        let y_abs = y.get_state_variable(index).abs();
        let y_next_abs = y_next.get_state_variable(index).abs();

        // Accumulate the scaled error.
        let scale = Tol::ABS + Tol::REL * y_abs.max(y_next_abs);
        sum += (error.get_state_variable(index) / scale).powi(2);
        n += 1.0;
    }

    // Note: The lower bound on n avoids a division by 0 for empty states.
    (sum / n.max(1.0)).sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;
    use numtest::*;

    /// ODE with the analytical solution `y(t) = exp(sin(t))` for `y(0) = 1`.
    ///
    /// # Arguments
    ///
    /// * `t` - Time.
    /// * `y` - State.
    ///
    /// # Returns
    ///
    /// State derivative.
    fn f(t: f64, y: &f64) -> f64 {
        y * t.cos()
    }

    #[test]
    fn test_rk45_propagate_order() {
        // Error at t = 1 when using n fixed steps.
        let error = |n: u32| {
            let h = 1.0 / f64::from(n);
            let mut y = 1.0;
            for i in 0..n {
                <RK45 as Integrator<f64>>::propagate(&f, f64::from(i) * h, h, &mut y);
            }
            (y - 1.0_f64.sin().exp()).abs()
        };

        // Check that the global error is fifth-order.
        let order = (error(20) / error(40)).log2();
        assert!((order - 5.0).abs() < 0.3, "order = {order}");
    }

    #[test]
    fn test_rk45_propagate_adaptive_accepted() {
        // Take a step that is small enough to be accepted immediately.
        let mut y = 1.0;
        let (h_taken, h_next) =
            <RK45 as Integrator<f64>>::propagate_adaptive(&f, 0.0, 0.01, &mut y);

        // Check that the requested step was taken and that the next step is larger.
        assert_eq!(h_taken, 0.01);
        assert!(h_next > h_taken);
        assert_equal_to_decimal!(y, 0.01_f64.sin().exp(), 13);
    }

    #[test]
    fn test_rk45_propagate_adaptive_rejected() {
        // Take a step that is too large.
        let mut y = 1.0;
        let (h_taken, h_next) =
            <RK45 as Integrator<f64>>::propagate_adaptive(&f, 0.0, 10.0, &mut y);

        // Check that a smaller step was taken, and that the step size doesn't grow afterwards.
        assert!(h_taken < 10.0);
        assert!(h_next <= h_taken);
        assert!((y - h_taken.sin().exp()).abs() < 1e-2);
    }

    #[test]
    #[should_panic(
        expected = "The step size required to satisfy the error tolerances is too small."
    )]
    fn test_rk45_propagate_adaptive_panic() {
        let mut y = 1.0;
        <RK45 as Integrator<f64>>::propagate_adaptive(
            &|_t: f64, _y: &f64| f64::NAN,
            0.0,
            0.1,
            &mut y,
        );
    }
}
