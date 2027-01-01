use crate::events::event_manager::EventManager;
use crate::events::methods::EventDetectionMethod;
use crate::integrators::integrator_trait::Integrator;
use crate::ode_state::ode_state_trait::OdeState;
use crate::solution::Solution;
use crate::solve_ivp_adaptive::solve_ivp_adaptive;

/// Solve an initial value problem.
///
/// # Type Parameters
///
/// * `T` - ODE state type (any type implementing the [`OdeState`] trait).
/// * `I` - Integrator type (any type implementing the [`Integrator`] trait).
///
/// # Arguments
///
/// * `f` - Function defining the ordinary differential equation, `dy/dt = f(t,y)`.
/// * `t0` - Initial time.
/// * `y0` - Initial condition.
/// * `tf` - Final time.
/// * `h` - Time step. For adaptive integrators (e.g. [`RK45`](crate::RK45)), this is only the
///   initial step size.
/// * `event_manager` - Event manager.
///
/// # Returns
///
/// Solution of the initial value problem.
///
/// # Panics
///
/// For adaptive integrators:
///
/// * If `h` is zero or not finite.
/// * If the error tolerances cannot be satisfied (e.g. if the solution has a singularity).
///
/// # Warning
///
/// Events are detected by comparing the signs of the event function at the start and end of each
/// step. Adaptive integrators can take large steps, so an event function that crosses 0 an even
/// number of times within one step will go undetected.
///
/// # Note
///
/// The initial value problem can be specified in one of the following three ways:
///
/// | Problem Type | Ordinary Differential Equation | Initial Condition |
/// | ------------ | ------------------------------ | ------------------ |
/// | scalar-valued | $$\frac{dy}{dt}=f(t,y)\quad\quad\left\(f:\mathbb{R}\times\mathbb{R}\to\mathbb{R}\right\)$$ | $$y(t_{0})=y_{0}\quad\quad\left(y_{0}\in\mathbb{R}\right)$$ |
/// | vector-valued | $$\frac{d\mathbf{y}}{dt}=\mathbf{f}(t,\mathbf{y})\quad\quad\left\(\mathbf{f}:\mathbb{R}\times\mathbb{R}^{p}\to\mathbb{R}^{p}\right\)$$ | $$\mathbf{y}(t_{0})=\mathbf{y}\_{0}\quad\quad\left(\mathbf{y}_{0}\in\mathbb{R}^{p}\right)$$ |
/// | matrix-valued | $$\frac{d\mathbf{Y}}{dt}=\mathbf{F}(t,\mathbf{Y})\quad\quad\left\(\mathbf{F}:\mathbb{R}\times\mathbb{R}^{p\times r}\to\mathbb{R}^{p\times r}\right\)$$ | $$\mathbf{Y}(t_{0})=\mathbf{Y}\_{0}\quad\quad\left(\mathbf{Y}_{0}\in\mathbb{R}^{p\times r}\right)$$ |
///
/// # Note
///
/// The solution will always include the final time point `t_end`, even if this requires taking a
/// smaller final step than the specified step size. This ensures that the solution covers the
/// entire integration interval exactly.
///
/// # Note
///
/// When an event that does not terminate integration is detected, the event is added to the
/// solution as an extra sample (after applying the state reset, if there is one). Integration then
/// restarts from the event and continues on to the originally scheduled sample times.
///
/// # Examples
///
/// ## Solving a scalar-valued initial value problem
///
/// Let's solve the IVP
///
/// $$
/// \frac{dy}{dt}=y,\quad y(0)=1
/// $$
///
/// over the time interval $t\in\[0,3\]$.
///
/// We need to write the ODE in the form
///
/// $$
/// \frac{dy}{dt}=f(t,y)
/// $$
///
/// In this case, we have
///
/// $$
/// f(t,y)=y
/// $$
///
/// Note that this ODE is actually independent of time ($t$). The initial time ($t_{0}$) and
/// corresponding initial condition ($y_{0}=y(t_{0})$) are
///
/// $$
/// \begin{aligned}
///     t_{0}&=0 \\\\
///     y_{0}&=0
/// \end{aligned}
/// $$
///
/// while the final time is just $t_{f}=3$. Choosing a time step of $h=1$, we are ready to solve
/// this IVP using `solve_ivp`.
///
/// ```
/// use numint::{solve_ivp, Euler};
///
/// // Function defining the ODE.
/// let f = |_t: f64, y: &f64| *y;
///
/// // Initial condition.
/// let y0 = 1.0;
///
/// // Initial and final time.
/// let t0 = 0.0;
/// let tf = 3.0;
///
/// // Time step.
/// let h = 1.0;
///
/// // Solve the initial value problem.
/// let sol = solve_ivp::<f64, Euler>(&f, t0, &y0, tf, h, None);
///
/// // Check the results.
/// assert_eq!(sol.t, [0.0, 1.0, 2.0, 3.0]);
/// assert_eq!(sol.y, [1.0, 2.0, 4.0, 8.0]);
/// ```
pub fn solve_ivp<T: OdeState + 'static, I: Integrator<T>>(
    f: &impl Fn(f64, &T) -> T,
    t0: f64,
    y0: &T,
    tf: f64,
    h: f64,
    mut event_manager: Option<&mut EventManager<T>>,
) -> Solution<T> {
    // Adaptive integrators choose their own sample times.
    if I::IS_ADAPTIVE {
        return solve_ivp_adaptive::<T, I>(f, t0, y0, tf, h, event_manager);
    }

    // Initialize the struct to store the solution. This:
    //  --> Preallocates memory for the time and solution vectors.
    //  --> Stores the initial conditions in the solution.
    let mut sol = Solution::new_for_ivp(y0, t0, tf, h);

    // Number of time steps between the initial and final times.
    let n = ((tf - t0) / h).ceil() as usize;

    // Current time.
    let mut t = t0;

    // State at the current time.
    let mut y = y0.clone();

    // Whether integration was restarted from an event since the last sample time. If so, the
    // current time is between two sample times.
    let mut restarted = false;

    // Solve the initial value problem.
    'integration: for i in 1..=n {
        // Next sample time, landing exactly on the final time for the last step.
        let t_next = if i == n { tf } else { t0 + (i as f64) * h };

        // Advance to the next sample time. This takes a single step, unless an event is detected
        // and integration has to be restarted from it.
        loop {
            // Step size to reach the next sample time.
            let h_step = if restarted || i == n { t_next - t } else { h };

            // Propagate the state to the next sample time.
            let mut y_next = y.clone();
            I::propagate(f, t, h_step, &mut y_next);

            // Detect the first event within this step.
            let event = event_manager.as_deref_mut().and_then(|manager| {
                match manager.detect_events::<I>(f, t, &y, &y_next, h_step) {
                    (Some(idx_event), Some(h_event)) => Some((manager, idx_event, h_event)),
                    _ => None,
                }
            });

            // If there was no event, store the solution and continue on to the next step.
            let Some((manager, idx_event, h_event)) = event else {
                sol.t.push(t_next);
                sol.y.push(y_next.clone());
                t = t_next;
                y = y_next;
                restarted = false;
                break;
            };

            // Propagate the state to the event.
            //  --> If the event is exactly at the start or end of the step, don't perform any
            //      propagation (since we already know the corresponding states at those times).
            let mut t_event = t_next;
            let mut y_event = y_next.clone();
            if h_event != h_step {
                t_event = t + h_event;

                // Rounding can put the event time slightly past the next sample time.
                if (t_next - t_event) * h < 0.0 {
                    t_event = t_next;
                }

                y_event = y;
                if h_event != 0.0 {
                    I::propagate(f, t, h_event, &mut y_event);
                }
            }

            // Store the time and the value of the state when the event was detected.
            //  --> Note that if a state reset is done, this still stores the value at the event
            //      before the state reset.
            manager.store(t_event, &y_event, idx_event);

            // Terminate integration if the number of detections has reached the number of
            // detections requiring termination.
            //  --> Note that no state reset is done in this case.
            let event = &manager[idx_event];
            if manager.num_detections[idx_event] == event.termination.num_detections {
                sol.t.push(t_event);
                sol.y.push(y_event);
                break 'integration;
            }

            // Reset the state.
            if let Some(s) = &event.s {
                y_event = s(t_event, &y_event);
            }

            // Store the solution at the event.
            sol.t.push(t_event);
            sol.y.push(y_event.clone());

            // Step size used to move slightly past the event.
            let h_leave = (1e-6 * h.abs()).max(16.0 * f64::EPSILON * t_event.abs());

            // Restart integration from the event.
            //  --> Approximate event times can be before the actual zero crossing, in which case
            //      restarting event detection from there could detect the same crossing again.
            //      Instead, finish this step without event detection. Do the same if the event is
            //      almost at the next sample time.
            let mut step_complete = t_event == t_next;
            let finish_step = !matches!(event.method, EventDetectionMethod::Exact)
                || (t_next - t_event).abs() <= h_leave;
            if !step_complete && finish_step {
                // If the state wasn't reset, the state at the next sample time is already known.
                y = y_next;
                if event.s.is_some() {
                    y = y_event;
                    I::propagate(f, t_event, t_next - t_event, &mut y);
                }
                t = t_next;
                sol.t.push(t);
                sol.y.push(y.clone());
                step_complete = true;
            } else {
                t = t_event;
                y = y_event;
            }

            // Integration is complete if we've reached the final time.
            if t == tf {
                break 'integration;
            }

            // Move slightly past the event without performing event detection. Otherwise, the next
            // step could start where the event function is (almost) 0 and detect the same event
            // again.
            let h_leave = h_leave.copysign(h);
            I::propagate(f, t, h_leave, &mut y);
            t += h_leave;
            restarted = true;

            // Continue on to the next sample time if this step is complete.
            if step_complete {
                break;
            }
        }
    }

    // Free up any unused memory.
    sol.shrink_to_fit();

    sol
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "nalgebra")]
    use crate::StateIndex;
    use crate::events::event::{Event, Termination};
    use crate::events::event_manager::EventManager;
    use crate::{Direction, Euler, RK4};
    #[cfg(feature = "nalgebra")]
    use nalgebra::{DVector, SMatrix, dvector};
    use numtest::*;

    #[test]
    fn test_solve_ivp_event_at_current_time() {
        // Function defining the ODE: dy/dt = y.
        let f = |_t: f64, y: &f64| *y;

        // Initial condition.
        let y0 = 1.0;

        // Initial and final time.
        let t0 = 0.0;
        let tf = 3.0;

        // Time step.
        let h = 1.0;

        // Event that triggers at exactly t = 1.0.
        let event = Event::new(|t: f64, _y: &f64| t - 1.0);

        // Event manager.
        let mut event_manager = EventManager::new(vec![&event]);

        // Solve the initial value problem.
        let sol = solve_ivp::<f64, Euler>(&f, t0, &y0, tf, h, Some(&mut event_manager));

        // Check that the event is detected exactly at t = 1.0.
        assert!(sol.t.contains(&1.0));
        assert!(sol.y.len() >= 2);
    }

    #[test]
    fn test_solve_ivp_event_at_previous_time() {
        // Function defining the ODE: dy/dt = y.
        let f = |_t: f64, y: &f64| *y;

        // Initial condition.
        let y0 = 1.0;

        // Initial and final time.
        let t0 = 0.0;
        let tf = 2.0;

        // Time step.
        let h = 1.0;

        // Event that triggers at exactly t = 0.0.
        let event = Event::new(|t: f64, _y: &f64| t - 0.0);

        // Event manager.
        let mut event_manager = EventManager::new(vec![&event]);

        // Solve the initial value problem.
        let sol = solve_ivp::<f64, Euler>(&f, t0, &y0, tf, h, Some(&mut event_manager));

        // Check that the event is detected at t = 0.0.
        assert_eq!(sol.t[0], 0.0);
    }

    #[test]
    fn test_solve_ivp_event_between_time_steps() {
        // Function defining the ODE: dy/dt = y.
        let f = |_t: f64, y: &f64| *y;

        // Initial condition.
        let y0 = 1.0;

        // Initial and final time.
        let t0 = 0.0;
        let tf = 3.0;

        // Time step.
        let h = 1.0;

        // Event that triggers when y reaches 1.5 (occurs between t = 0 and t = 1).
        let event = Event::new(|_t: f64, y: &f64| y - 1.5);

        // Event manager.
        let mut event_manager = EventManager::new(vec![&event]);

        // Solve the initial value problem.
        let sol = solve_ivp::<f64, Euler>(&f, t0, &y0, tf, h, Some(&mut event_manager));

        // Check that the event is detected between t = 0 and t = 1.
        assert!(sol.t.len() >= 2);
        let event_time = sol.t.last().unwrap();
        assert!(*event_time > 0.0 && *event_time < 1.0);

        // Check that the event state is approximately correct.
        let event_state = sol.y.last().unwrap();
        assert_equal_to_decimal!(*event_state, 1.5, 10);
    }

    /// https://en.wikipedia.org/wiki/Euler_method#Using_step_size_equal_to_1_(h_=_1)s
    #[test]
    fn test_solve_ivp_scalar() {
        // Function defining the ODE.
        let f = |_t: f64, y: &f64| *y;

        // Initial condition.
        let y0 = 1.0;

        // Initial and final time.
        let t0 = 0.0;
        let tf = 3.0;

        // Time step.
        let h = 1.0;

        // Solve the initial value problem.
        let sol = solve_ivp::<f64, Euler>(&f, t0, &y0, tf, h, None);

        // Check the results.
        assert_eq!(sol.t, [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(sol.y, [1.0, 2.0, 4.0, 8.0]);
    }

    #[test]
    fn test_solve_ivp_event_detection_on_state() {
        // Function defining the ODE.
        let f = |_t: f64, y: &f64| *y;

        // Initial condition.
        let y0 = 1.0;

        // Initial and final time.
        let t0 = 0.0;
        let tf = 3.0;

        // Time step.
        let h = 1.0;

        // Event.
        let event = Event::new(|_t: f64, y: &f64| y - 3.5);

        // Event manager.
        let mut event_manager = EventManager::new(vec![&event]);

        // Solve the initial value problem.
        let sol = solve_ivp::<f64, Euler>(&f, t0, &y0, tf, h, Some(&mut event_manager));

        // Check the results.
        assert_eq!(sol.t, [0.0, 1.0, 1.7499999999999998]);
        assert_eq!(sol.y, [1.0, 2.0, 3.4999999999999996]);
    }

    #[test]
    fn test_solve_ivp_state_reset() {
        // Function defining the ODE: dy/dt = -y (exponential decay).
        let f = |_t: f64, y: &f64| -y;

        // Initial condition.
        let y0 = 10.0;

        // Initial and final time.
        let t0 = 0.0;
        let tf = 3.0;

        // Time step.
        let h = 0.5;

        // Event that triggers when y drops below 5.0 and resets y to 10.0.
        let event = Event::new(|_t: f64, y: &f64| y - 5.0)
            .s(|_t: f64, _y: &f64| 10.0)
            .termination(Termination::new(0));

        // Event manager.
        let mut event_manager = EventManager::new(vec![&event]);

        // Solve the initial value problem.
        let sol = solve_ivp::<f64, Euler>(&f, t0, &y0, tf, h, Some(&mut event_manager));

        // Check that the final state is much higher than it would be without reset.
        let final_y = sol.y.last().unwrap();
        assert!(*final_y > 3.0);

        // Check that the event was detected at least once.
        assert!(event_manager.num_detections[0] > 0);

        // Check that multiple values in the solution are around 10.0 due to resets.
        let values_near_10 = sol.y.iter().filter(|&&y| (y - 10.0).abs() < 1.0).count();
        assert!(values_near_10 >= 2);
    }

    /// Solve `dy/dt = -1` with `y(0) = 1`, resetting the state to 1 whenever it reaches 0.25.
    ///
    /// # Arguments
    ///
    /// * `method` - Event detection method.
    ///
    /// # Returns
    ///
    /// * Solution over `t ∈ [0,2]` with a time step of 0.1.
    /// * Number of times the event was detected.
    fn sawtooth_helper(method: EventDetectionMethod) -> (Solution<f64>, usize) {
        let event = Event::new(|_t: f64, y: &f64| y - 0.25)
            .s(|_t: f64, _y: &f64| 1.0)
            .method(method)
            .termination(Termination::new(0));
        let mut manager = EventManager::new(vec![&event]);
        let f = |_t: f64, _y: &f64| -1.0;
        let sol = solve_ivp::<f64, RK4>(&f, 0.0, &1.0, 2.0, 0.1, Some(&mut manager));
        (sol, manager.num_detections[0])
    }

    #[test]
    fn test_solve_ivp_state_reset_restarts_integration() {
        // The state is reset at t = 0.75 and t = 1.5.
        for method in [
            EventDetectionMethod::Exact,
            EventDetectionMethod::LinearInterpolation,
        ] {
            let (sol, num_detections) = sawtooth_helper(method);
            assert_eq!(num_detections, 2);

            // Check that the solution has all 21 scheduled sample times plus the 2 events.
            assert_eq!(sol.t.len(), 23);
            assert_equal_to_decimal!(sol.t[8], 0.75, 14);
            assert_equal_to_decimal!(sol.y[8], 1.0, 14);

            // Check the solution against the analytical solution away from the resets.
            for (t, y) in sol.t.iter().zip(&sol.y) {
                if (t - 0.75).abs() > 1e-9 && (t - 1.5).abs() > 1e-9 {
                    assert_equal_to_decimal!(*y, 1.0 - t % 0.75, 13);
                }
            }
        }

        // Check that left and right interpolation also reset once per crossing.
        for method in [
            EventDetectionMethod::LeftInterpolation,
            EventDetectionMethod::RightInterpolation,
        ] {
            let (sol, num_detections) = sawtooth_helper(method);
            assert_eq!(num_detections, 2);
            assert!(sol.y.iter().all(|&y| y > 0.15));
        }
    }

    #[test]
    fn test_solve_ivp_state_reset_bouncing_ball() {
        // Ball dropped from a height of 1 with unit gravity, bouncing with a restitution of 0.5.
        let event = Event::new(|_t: f64, y: &Vec<f64>| y[0])
            .direction(Direction::Decreasing)
            .s(|_t: f64, y: &Vec<f64>| vec![0.0, -0.5 * y[1]])
            .termination(Termination::new(4));
        let mut manager = EventManager::new(vec![&event]);
        let f = |_t: f64, y: &Vec<f64>| vec![y[1], -1.0];

        // Use a time step that's larger than the last arc, so that two impacts are in one step.
        let sol =
            solve_ivp::<Vec<f64>, RK4>(&f, 0.0, &vec![1.0, 0.0], 10.0, 1.3, Some(&mut manager));

        // The first impact is at t = √2, and the next three arcs last √2, √2/2, and √2/4.
        assert_eq!(manager.num_detections[0], 4);
        assert_equal_to_decimal!(*sol.t.last().unwrap(), 2.75 * 2.0_f64.sqrt(), 13);
    }

    #[test]
    fn test_solve_ivp_state_reset_time_event_detected_once() {
        // Add 1 to the state at a time that is (1) between and (2) exactly at sample times.
        for t_event in [0.7, 1.0] {
            for method in [
                EventDetectionMethod::Exact,
                EventDetectionMethod::LinearInterpolation,
                EventDetectionMethod::LeftInterpolation,
                EventDetectionMethod::RightInterpolation,
            ] {
                let event = Event::new(move |t: f64, _y: &f64| t - t_event)
                    .s(|_t: f64, y: &f64| y + 1.0)
                    .method(method)
                    .termination(Termination::new(0));
                let mut manager = EventManager::new(vec![&event]);
                let f = |_t: f64, _y: &f64| 0.0;
                let sol = solve_ivp::<f64, RK4>(&f, 0.0, &0.0, 2.0, 0.5, Some(&mut manager));

                // Check that the state was only reset once.
                assert_eq!(manager.num_detections[0], 1);
                assert_eq!(*sol.t.last().unwrap(), 2.0);
                assert_eq!(*sol.y.last().unwrap(), 1.0);
            }
        }
    }

    #[test]
    fn test_solve_ivp_event_at_sample_time_detected_once() {
        // Consider a range of time steps and event function slopes, since whether an event is
        // detected twice depends on how the event time is rounded.
        for i in 1..50 {
            for slope in [0.1, 0.3, 0.7, 1.0, 3.0] {
                for reset in [false, true] {
                    for method in [
                        EventDetectionMethod::Exact,
                        EventDetectionMethod::LinearInterpolation,
                        EventDetectionMethod::LeftInterpolation,
                        EventDetectionMethod::RightInterpolation,
                    ] {
                        // Define an event exactly at the third sample time after the initial time.
                        let h = 0.0137 * f64::from(i);
                        let t_event = 3.0 * h;
                        let mut event = Event::new(move |t: f64, _y: &f64| slope * (t - t_event))
                            .method(method)
                            .termination(Termination::new(0));
                        if reset {
                            event = event.s(|_t: f64, y: &f64| y + 1.0);
                        }
                        let mut manager = EventManager::new(vec![&event]);

                        // Solve an ODE where the state is constant (besides the state reset).
                        let f = |_t: f64, _y: &f64| 0.0;
                        let sol =
                            solve_ivp::<f64, RK4>(&f, 0.0, &0.0, 6.0 * h, h, Some(&mut manager));

                        // Check that the event was only detected once.
                        assert_eq!(manager.num_detections[0], 1, "h = {h}, slope = {slope}");
                        assert!(sol.t.is_sorted());
                        assert_eq!(*sol.t.last().unwrap(), 6.0 * h);
                        assert_eq!(*sol.y.last().unwrap(), f64::from(u8::from(reset)));
                    }
                }
            }
        }
    }

    #[test]
    fn test_solve_ivp_nonterminal_event_without_reset() {
        // Solve the time-dependent ODE dy/dt = cos(t), detecting the zero crossing at t = π.
        let event = Event::new(|_t: f64, y: &f64| *y).termination(Termination::new(0));
        let mut manager = EventManager::new(vec![&event]);
        let f = |t: f64, _y: &f64| t.cos();
        let sol = solve_ivp::<f64, RK4>(&f, 0.1, &0.1_f64.sin(), 5.0, 0.1, Some(&mut manager));

        // Check that detecting the event did not affect the solution.
        assert_eq!(manager.num_detections[0], 1);
        for (t, y) in sol.t.iter().zip(&sol.y) {
            assert_equal_to_decimal!(*y, t.sin(), 7);
        }
    }

    #[test]
    fn test_solve_ivp_terminal_event_requires_sign_change() {
        // Solve dy/dt = 1 with y(0) = 0, terminating when y = 2.5.
        for (method, t_exp) in [
            (EventDetectionMethod::Exact, 2.5),
            (EventDetectionMethod::LinearInterpolation, 2.5),
            (EventDetectionMethod::LeftInterpolation, 2.0),
            (EventDetectionMethod::RightInterpolation, 3.0),
        ] {
            let event = Event::new(|_t: f64, y: &f64| y - 2.5).method(method);
            let mut manager = EventManager::new(vec![&event]);
            let f = |_t: f64, _y: &f64| 1.0;
            let sol = solve_ivp::<f64, RK4>(&f, 0.0, &0.0, 5.0, 1.0, Some(&mut manager));

            // Check that integration continues until the step with the zero crossing.
            assert_equal_to_decimal!(*sol.t.last().unwrap(), t_exp, 15);
            assert_equal_to_decimal!(*sol.y.last().unwrap(), t_exp, 15);
        }

        // Check that integration reaches the final time if there is no zero crossing.
        for method in [
            EventDetectionMethod::Exact,
            EventDetectionMethod::LinearInterpolation,
            EventDetectionMethod::LeftInterpolation,
            EventDetectionMethod::RightInterpolation,
        ] {
            let event = Event::new(|_t: f64, y: &f64| y - 10.0).method(method);
            let mut manager = EventManager::new(vec![&event]);
            let f = |_t: f64, _y: &f64| 1.0;
            let sol = solve_ivp::<f64, RK4>(&f, 0.0, &0.0, 5.0, 1.0, Some(&mut manager));
            assert_eq!(manager.num_detections[0], 0);
            assert_eq!(*sol.t.last().unwrap(), 5.0);
        }
    }

    #[test]
    fn test_solve_ivp_terminal_event_after_other_event_in_same_step() {
        // Define a nonterminal event at t = 0.3 and a terminal event at t = 0.6.
        let event_1 = Event::new(|t: f64, _y: &f64| t - 0.3).termination(Termination::new(0));
        let event_2 = Event::new(|t: f64, _y: &f64| t - 0.6);
        let mut manager = EventManager::new(vec![&event_1, &event_2]);
        let f = |_t: f64, _y: &f64| 1.0;
        let sol = solve_ivp::<f64, RK4>(&f, 0.0, &0.0, 3.0, 1.0, Some(&mut manager));

        // Check that both events were detected within the first step.
        assert_arrays_equal_to_decimal!(sol.t, [0.0, 0.3, 0.6], 15);
        assert_arrays_equal_to_decimal!(sol.y, [0.0, 0.3, 0.6], 15);
    }

    #[test]
    #[cfg(feature = "nalgebra")]
    fn test_solve_ivp_vector() {
        // Spring-mass-damper parameters.
        let b = 5.0; // damping constant [N.s/m]
        let k = 1.0; // spring constant [N/m]
        let m = 2.0; // mass [kg]

        // Initial conditions.
        let x0 = 1.0; // initial position [m]
        let xdot0 = 0.0; // initial velocity [m/s]

        // Function defining the ODE.
        let f = |t: f64, y: &DVector<f64>| {
            DVector::<f64>::from_row_slice(&[
                y[1],
                -(b / m) * y[1] - (k / m) * y[0] + (1.0 / m) * t.sin(),
            ])
        };

        // Initial condition.
        let y0 = dvector![x0, xdot0];

        // Initial and final time.
        let t0 = 0.0;
        let tf = 1.0;

        // Time step.
        let h = 0.1;

        // Solve the initial value problem.
        let sol = solve_ivp::<DVector<f64>, Euler>(&f, t0, &y0, tf, h, None);

        // Check the results.
        assert_arrays_equal_to_decimal!(
            sol.t,
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            15
        );
        assert_arrays_equal!(
            sol.get_state_variable::<DVector<f64>>(&StateIndex::Vector(0)),
            [
                1.0,
                1.0,
                0.995,
                0.9867491670832341,
                0.976579389049635,
                0.9654959107223262,
                0.9542474967431397,
                0.9433808343981592,
                0.9332828125226833,
                0.9242134803802741,
                0.9163318476653514
            ]
        );
        assert_arrays_equal!(
            sol.get_state_variable::<DVector<f64>>(&StateIndex::Vector(1)),
            [
                0.0,
                -0.05,
                -0.0825083291676586,
                -0.10169778033599089,
                -0.11083478327308789,
                -0.11248413979186514,
                -0.10866662344980502,
                -0.10098021875475897,
                -0.09069332142409263,
                -0.0788163271492275,
                -0.06615657389956016
            ]
        );
    }

    #[test]
    #[cfg(feature = "nalgebra")]
    fn test_solve_ivp_matrix() {
        // Function defining the ODE.
        let f = |t: f64, y: &SMatrix<f64, 2, 2>| {
            SMatrix::<f64, 2, 2>::from_row_slice(&[
                y[(0, 1)],
                -2.5 * y[(0, 1)] - 0.5 * y[(0, 0)] + 0.5 * t.sin(),
                y[(1, 0)],
                0.5 * y[(1, 1)],
            ])
        };
        // Initial condition.
        let y0 = SMatrix::<f64, 2, 2>::from_row_slice(&[1.0, 0.0, 1.0, 1.0]);

        // Initial and final time.
        let t0 = 0.0;
        let tf = 1.0;

        // Time step.
        let h = 0.1;

        // Solve the initial value problem.
        let sol = solve_ivp::<SMatrix<f64, 2, 2>, Euler>(&f, t0, &y0, tf, h, None);

        // Check the results.
        assert_arrays_equal_to_decimal!(
            sol.t,
            [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            15
        );
        assert_eq!(
            sol.get_state_variable::<Vec<f64>>(&StateIndex::Matrix(0, 0)),
            [
                1.0,
                1.0,
                0.995,
                0.9867491670832341,
                0.976579389049635,
                0.9654959107223262,
                0.9542474967431397,
                0.9433808343981592,
                0.9332828125226833,
                0.9242134803802741,
                0.9163318476653514
            ]
        );
        assert_eq!(
            sol.get_state_variable::<Vec<f64>>(&StateIndex::Matrix(0, 1)),
            [
                0.0,
                -0.05,
                -0.0825083291676586,
                -0.10169778033599089,
                -0.11083478327308789,
                -0.11248413979186514,
                -0.10866662344980502,
                -0.10098021875475897,
                -0.09069332142409263,
                -0.0788163271492275,
                -0.06615657389956016
            ]
        );
        assert_eq!(
            sol.get_state_variable::<Vec<f64>>(&StateIndex::Matrix(1, 0)),
            [
                1.0,
                1.1,
                1.2100000000000002,
                1.3310000000000002,
                1.4641000000000002,
                1.61051,
                1.7715610000000002,
                1.9487171,
                2.1435888100000002,
                2.357947691,
                2.5937424601
            ]
        );
        assert_eq!(
            sol.get_state_variable::<Vec<f64>>(&StateIndex::Matrix(1, 1)),
            [
                1.0,
                1.05,
                1.1025,
                1.1576250000000001,
                1.2155062500000002,
                1.2762815625000004,
                1.3400956406250004,
                1.4071004226562505,
                1.477455443789063,
                1.5513282159785162,
                1.628894626777442
            ]
        );
    }

    #[test]
    fn test_solve_ivp_stress_time_termination() {
        // Function defining the ODE.
        let f = |_t: f64, _y: &f64| 1.0;

        // Initial condition.
        let y0 = 0.0;

        // Time step.
        let h = 1.0;

        // Initial and final time.
        let t0 = 0.0;
        let tf = 4.5;

        // Solve the initial value problem.
        let sol = solve_ivp::<f64, Euler>(&f, t0, &y0, tf, h, None);

        // Check the results.
        assert_eq!(sol.t, [0.0, 1.0, 2.0, 3.0, 4.0, 4.5]);
        assert_arrays_equal!(sol.y, [0.0, 1.0, 2.0, 3.0, 4.0, 4.5]);
    }
}
