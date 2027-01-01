/// Error tolerances used by adaptive integrators (e.g. [`RK45`](crate::RK45)).
///
/// A step is accepted when the root-mean-square of `eᵢ / (ABS + REL * max(|yᵢ(t)|, |yᵢ(t + h)|))`
/// over all state variables is at most 1, where `eᵢ` is the estimated local error of the `i`th
/// state variable.
///
/// # Example
///
/// ```
/// use numtest::*;
///
/// use numint::{RK45, Tolerances, solve_ivp};
///
/// // Define a set of tight tolerances.
/// struct Tight;
///
/// impl Tolerances for Tight {
///     const REL: f64 = 1e-10;
///     const ABS: f64 = 1e-12;
/// }
///
/// // Solve dy/dt = y with y(0) = 1, using an initial step size of 0.1.
/// let f = |_t: f64, y: &f64| *y;
/// let sol = solve_ivp::<f64, RK45<Tight>>(&f, 0.0, &1.0, 1.0, 0.1, None);
///
/// // Check the final state against the analytical solution, y(t) = eᵗ.
/// assert_equal_to_decimal!(*sol.y.last().unwrap(), 1.0_f64.exp(), 9);
/// ```
pub trait Tolerances {
    /// Relative tolerance.
    const REL: f64;

    /// Absolute tolerance. This should be positive, since a state variable equal to 0 has no
    /// meaningful relative error.
    const ABS: f64;
}

/// Default error tolerances (relative tolerance of `1e-3` and absolute tolerance of `1e-6`).
pub struct DefaultTolerances;

impl Tolerances for DefaultTolerances {
    const REL: f64 = 1e-3;
    const ABS: f64 = 1e-6;
}
