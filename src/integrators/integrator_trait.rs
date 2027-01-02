use crate::ode_state::ode_state_trait::OdeState;

/// Trait defining an integration method.
pub trait Integrator<T: OdeState> {
    /// Whether this integrator chooses its own step sizes in
    /// [`Integrator::propagate_adaptive`]. Defaults to `false`.
    const IS_ADAPTIVE: bool = false;

    /// Propagate the state forward one time step.
    ///
    /// # Arguments
    ///
    /// * `f` - Function defining the ordinary differential equation, `dy/dt = f(t,y)`. See the
    ///   [Overview](crate#overview) section in the documentation for more information.
    /// * `t` - Current sample time.
    /// * `h` - Step size.
    /// * `y` - Current state (i.e. solution at the current sample time).
    ///
    /// # Note
    ///
    /// This method modifies the state, `y`, in-place.
    ///
    /// * Before this method called, `y` corresponds to the state at the current sample time, `t`.
    /// * After this method is called, `y` corresponds to the state at the next sample time,
    ///   `t + h`.
    fn propagate(f: &impl Fn(f64, &T) -> T, t: f64, h: f64, y: &mut T);

    /// Propagate the state forward one time step, allowing the integrator to adjust the step size.
    ///
    /// Unlike [`Integrator::propagate`], which always takes a step of exactly `h`, an adaptive
    /// integrator may take a smaller step to satisfy its error tolerances. By default, this method
    /// calls [`Integrator::propagate`] and returns `(h, h)`.
    ///
    /// # Arguments
    ///
    /// * `f` - Function defining the ordinary differential equation, `dy/dt = f(t,y)`. See the
    ///   [Overview](crate#overview) section in the documentation for more information.
    /// * `t` - Current sample time.
    /// * `h` - Step size to attempt.
    /// * `y` - Current state (i.e. solution at the current sample time). This is modified in-place
    ///   to be the state at the next sample time, `t + h_taken`.
    ///
    /// # Returns
    ///
    /// * `h_taken` - Step size that was actually taken.
    /// * `h_next` - Suggested step size for the next step.
    ///
    /// # Panics
    ///
    /// * If an adaptive integrator cannot satisfy its error tolerances.
    ///
    /// # Example
    ///
    /// ```
    /// use numint::{Integrator, RK45};
    ///
    /// // Attempt a step that is too large for dy/dt = -100y.
    /// let f = |_t: f64, y: &f64| -100.0 * y;
    /// let mut y = 1.0;
    /// let (h_taken, _h_next) =
    ///     <RK45 as Integrator<f64>>::propagate_adaptive(&f, 0.0, 1.0, &mut y);
    ///
    /// // The integrator took a smaller step.
    /// assert!(h_taken < 1.0);
    /// ```
    fn propagate_adaptive(f: &impl Fn(f64, &T) -> T, t: f64, h: f64, y: &mut T) -> (f64, f64) {
        Self::propagate(f, t, h, y);
        (h, h)
    }
}
