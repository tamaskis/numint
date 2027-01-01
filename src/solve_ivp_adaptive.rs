use crate::events::event_manager::EventManager;
use crate::events::methods::EventDetectionMethod;
use crate::integrators::integrator_trait::Integrator;
use crate::ode_state::ode_state_trait::OdeState;
use crate::solution::Solution;

/// Solve an initial value problem using an adaptive integrator.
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
/// * `h` - Initial step size. Only its magnitude is used.
/// * `event_manager` - Event manager.
///
/// # Returns
///
/// Solution of the initial value problem.
///
/// # Panics
///
/// * If `h` is zero or not finite.
/// * If the integrator cannot satisfy its error tolerances.
pub(crate) fn solve_ivp_adaptive<T: OdeState + 'static, I: Integrator<T>>(
    f: &impl Fn(f64, &T) -> T,
    t0: f64,
    y0: &T,
    tf: f64,
    h: f64,
    mut event_manager: Option<&mut EventManager<T>>,
) -> Solution<T> {
    assert!(
        h.is_finite() && h != 0.0,
        "The time step must be finite and nonzero."
    );

    // Initialize the solution with the initial condition.
    //  --> Note that the number of steps isn't known in advance, so we only preallocate memory for
    //      a single step.
    let mut sol = Solution::new_for_ivp(y0, t0, tf, tf - t0);

    // Current sample time.
    let mut t = t0;

    // State at the current sample time.
    let mut y = y0.clone();

    // Step size, pointing from the initial time towards the final time.
    let mut h = h.abs().copysign(tf - t0);

    // Note: Comparing directions (instead of checking t != tf) also ends the loop if a time is NaN.
    while (tf - t) * h > 0.0 {
        // Don't step past the final time.
        if h.abs() > (tf - t).abs() {
            h = tf - t;
        }

        // Take one step. The step actually taken may be smaller than the one requested.
        let mut y_next = y.clone();
        let (h_taken, h_next) = I::propagate_adaptive(f, t, h, &mut y_next);

        // Get the next sample time, landing exactly on the final time.
        let t_next = if h_taken == tf - t { tf } else { t + h_taken };

        // Detect the first event within this step.
        let event = event_manager.as_deref_mut().and_then(|manager| {
            match manager.detect_events::<I>(f, t, &y, &y_next, h_taken) {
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
            h = h_next;
            continue;
        };

        // Propagate the state to the event.
        let mut t_event = t_next;
        let mut y_event = y_next.clone();
        if h_event != h_taken {
            t_event = t + h_event;

            // Rounding can put the event time slightly past the final time.
            if (t_next - t_event) * h < 0.0 {
                t_event = t_next;
            }

            y_event = y;
            if h_event != 0.0 {
                I::propagate(f, t, h_event, &mut y_event);
            }
        }

        // Store the event (before any state reset).
        manager.store(t_event, &y_event, idx_event);

        // Terminate integration if the event has been detected the required number of times.
        let event = &manager[idx_event];
        if manager.num_detections[idx_event] == event.termination.num_detections {
            sol.t.push(t_event);
            sol.y.push(y_event);
            break;
        }

        // Reset the state.
        if let Some(s) = &event.s {
            y_event = s(t_event, &y_event);
        }

        // Store the solution at the event.
        sol.t.push(t_event);
        sol.y.push(y_event.clone());

        // Restart integration from the event.
        h = h_next;
        if t_event == t_next || matches!(event.method, EventDetectionMethod::Exact) {
            t = t_event;
            y = y_event;
        } else if event.s.is_none() {
            // Approximate event times can be before the actual zero crossing, in which case
            // restarting event detection from there could detect the same crossing again. Since the
            // state wasn't reset, just continue from the end of this step.
            sol.t.push(t_next);
            sol.y.push(y_next.clone());
            t = t_next;
            y = y_next;
        } else {
            // For the same reason, integrate the reset state to the end of this step without event
            // detection.
            //  --> Note that this can require multiple steps, since the step size was chosen based
            //      on the state before the reset.
            t = t_event;
            y = y_event;
            while t != t_next {
                let h_remaining = t_next - t;
                let (h_taken, h_next) = I::propagate_adaptive(f, t, h_remaining, &mut y);
                t = if h_taken == h_remaining {
                    t_next
                } else {
                    t + h_taken
                };
                h = h_next;
                sol.t.push(t);
                sol.y.push(y.clone());
            }
        }

        // Move slightly past the event without performing event detection. Otherwise, the next step
        // would start where the event function is (almost) 0 and detect the same event again.
        let h_leave = (1e-6 * h_taken.abs()).max(16.0 * f64::EPSILON * t.abs());
        if h_leave < (tf - t).abs() {
            let h_leave = h_leave.copysign(h);
            I::propagate(f, t, h_leave, &mut y);
            t += h_leave;
        } else if t != tf {
            // The final time is closer than that, so finish integrating.
            I::propagate(f, t, tf - t, &mut y);
            sol.t.push(tf);
            sol.y.push(y);
            break;
        }
    }

    // Free up any unused memory.
    sol.shrink_to_fit();

    sol
}

#[cfg(test)]
mod tests {
    use crate::{
        Direction, Event, EventDetectionMethod, EventManager, OdeState, RK45, StateIndex,
        Termination, Tolerances, solve_ivp,
    };
    use linalg_traits::{Mat, Matrix};
    use numtest::*;

    #[cfg(feature = "faer")]
    use faer::Mat as FMat;

    #[cfg(feature = "nalgebra")]
    use nalgebra::{DMatrix, DVector, SMatrix, SVector};

    #[cfg(feature = "ndarray")]
    use ndarray::{Array1, Array2};

    /// Tight error tolerances.
    struct Tight;

    impl Tolerances for Tight {
        const REL: f64 = 1e-10;
        const ABS: f64 = 1e-12;
    }

    /// Solve `dy/dt = -y` over `[0,1]` and check every state variable at the final time.
    ///
    /// # Type Parameters
    ///
    /// * `T` - ODE state type.
    ///
    /// # Arguments
    ///
    /// * `y0` - Initial condition.
    /// * `n` - Expected number of state variables.
    ///
    /// # Panics
    ///
    /// * If the solution or the number of state variables is incorrect.
    fn decay_helper<T: OdeState + 'static>(y0: &T, n: usize) {
        let f = |_t: f64, y: &T| y.mul(-1.0);
        let sol = solve_ivp::<T, RK45<Tight>>(&f, 0.0, y0, 1.0, 0.1, None);
        assert_eq!(y0.state_indices().count(), n);
        for index in y0.state_indices() {
            let y_exp = y0.get_state_variable(index) * (-1.0_f64).exp();
            let y = sol.y.last().unwrap().get_state_variable(index);
            assert_equal_to_decimal!(y, y_exp, 9);
        }
    }

    #[test]
    fn test_solve_ivp_adaptive_state_types() {
        decay_helper(&2.0, 1);
        decay_helper(&vec![1.0, 2.0, 3.0], 3);
        decay_helper(&Mat::from_row_slice(2, 1, &[1.0, 2.0]), 2);
    }

    #[test]
    #[cfg(feature = "nalgebra")]
    fn test_solve_ivp_adaptive_nalgebra() {
        decay_helper(&DVector::from_row_slice(&[1.0, 2.0]), 2);
        decay_helper(&SVector::<f64, 3>::new(1.0, 2.0, 3.0), 3);
        decay_helper(&DMatrix::from_row_slice(2, 1, &[1.0, 2.0]), 2);
        decay_helper(&SMatrix::<f64, 1, 2>::new(1.0, 2.0), 2);
    }

    #[test]
    #[cfg(feature = "ndarray")]
    fn test_solve_ivp_adaptive_ndarray() {
        decay_helper(&Array1::from_vec(vec![1.0, 2.0]), 2);
        decay_helper(
            &<Array2<f64> as Matrix<f64>>::from_row_slice(2, 1, &[1.0, 2.0]),
            2,
        );
    }

    #[test]
    #[cfg(feature = "faer")]
    fn test_solve_ivp_adaptive_faer() {
        decay_helper(
            &<FMat<f64> as Matrix<f64>>::from_row_slice(2, 1, &[1.0, 2.0]),
            2,
        );
    }

    #[test]
    fn test_solve_ivp_adaptive_step_sizes() {
        // Solve an ODE with a fast transient (time constant of 0.01) followed by slow dynamics.
        let f = |t: f64, y: &f64| -100.0 * (y - t.cos());
        let sol = solve_ivp::<f64, RK45>(&f, 0.0, &0.0, 2.0, 1.0, None);

        // Check that the step size was reduced, varied, and ended exactly at the final time.
        let steps: Vec<f64> = sol.t.windows(2).map(|t| t[1] - t[0]).collect();
        assert_eq!(sol.t.len(), sol.y.len());
        assert_eq!(*sol.t.last().unwrap(), 2.0);
        assert!(steps.iter().all(|&h| h > 0.0 && h < 0.2));
        assert!(steps.iter().copied().fold(0.0, f64::max) > 2.0 * steps[0]);

        // Check the final state against the analytical solution.
        let y_exp = (1e4 * 2.0_f64.cos() + 100.0 * 2.0_f64.sin()) / 10001.0;
        assert_equal_to_decimal!(*sol.y.last().unwrap(), y_exp, 2);
    }

    #[test]
    fn test_solve_ivp_adaptive_backward() {
        let f = |_t: f64, y: &f64| *y;
        let sol = solve_ivp::<f64, RK45<Tight>>(&f, 1.0, &1.0_f64.exp(), 0.0, 0.1, None);
        assert_eq!(*sol.t.last().unwrap(), 0.0);
        assert_equal_to_decimal!(*sol.y.last().unwrap(), 1.0, 9);
    }

    #[test]
    fn test_solve_ivp_adaptive_empty_interval() {
        let sol = solve_ivp::<f64, RK45>(&|_t: f64, y: &f64| *y, 1.0, &2.0, 1.0, 0.1, None);
        assert_eq!(sol.t, [1.0]);
        assert_eq!(sol.y, [2.0]);
    }

    #[test]
    #[should_panic(expected = "The time step must be finite and nonzero.")]
    fn test_solve_ivp_adaptive_zero_step_panic() {
        let _ = solve_ivp::<f64, RK45>(&|_t: f64, y: &f64| *y, 0.0, &2.0, 1.0, 0.0, None);
    }

    #[test]
    fn test_solve_ivp_adaptive_terminal_event() {
        // Solve dy/dt = y until y = 2.
        let event = Event::new(|_t: f64, y: &f64| y - 2.0);
        let mut manager = EventManager::new(vec![&event]);
        let f = |_t: f64, y: &f64| *y;
        let sol = solve_ivp::<f64, RK45<Tight>>(&f, 0.0, &1.0, 3.0, 0.1, Some(&mut manager));

        // Check that integration was terminated at t = ln(2).
        assert_equal_to_decimal!(*sol.t.last().unwrap(), 2.0_f64.ln(), 9);
        assert_equal_to_decimal!(*sol.y.last().unwrap(), 2.0, 14);
    }

    #[test]
    fn test_solve_ivp_adaptive_nonterminal_events() {
        for method in [
            EventDetectionMethod::Exact,
            EventDetectionMethod::LinearInterpolation,
            EventDetectionMethod::LeftInterpolation,
            EventDetectionMethod::RightInterpolation,
        ] {
            // Solve dy/dt = cos(t), detecting the zero crossings at t = π, 2π, and 3π.
            let event = Event::new(|_t: f64, y: &f64| *y)
                .method(method)
                .termination(Termination::new(0));
            let mut manager = EventManager::new(vec![&event]);
            let f = |t: f64, _y: &f64| t.cos();
            let sol = solve_ivp::<f64, RK45<Tight>>(
                &f,
                0.1,
                &0.1_f64.sin(),
                10.0,
                0.1,
                Some(&mut manager),
            );

            // Check that each crossing was detected once, and that the solution was unaffected.
            assert_eq!(manager.num_detections[0], 3);
            assert!(sol.t.is_sorted());
            assert_eq!(*sol.t.last().unwrap(), 10.0);
            assert_equal_to_decimal!(*sol.y.last().unwrap(), 10.0_f64.sin(), 8);
        }
    }

    /// All event detection methods.
    ///
    /// # Returns
    ///
    /// Array of all event detection methods.
    fn all_methods() -> [EventDetectionMethod; 4] {
        [
            EventDetectionMethod::Exact,
            EventDetectionMethod::LinearInterpolation,
            EventDetectionMethod::LeftInterpolation,
            EventDetectionMethod::RightInterpolation,
        ]
    }

    #[test]
    fn test_solve_ivp_adaptive_reset_once_per_crossing() {
        // Event functions that cross 0 at t = 0.7, where the crossing is still ahead after a reset
        // at an approximate event time. These are linear, convex, and concave, for which linear
        // interpolation is exact, early, and late, respectively.
        let event_functions: [fn(f64, &f64) -> f64; 3] = [
            |t, _y| t - 0.7,
            |t, _y| t * t - 0.49,
            |t, _y| t.sqrt() - 0.7_f64.sqrt(),
        ];
        for g in event_functions {
            for method in all_methods() {
                // Add 1 to the state at the event, where the state is otherwise constant.
                let event = Event::new(g)
                    .s(|_t: f64, y: &f64| y + 1.0)
                    .method(method)
                    .termination(Termination::new(0));
                let mut manager = EventManager::new(vec![&event]);
                let f = |_t: f64, _y: &f64| 0.0;
                let sol = solve_ivp::<f64, RK45>(&f, 0.0, &0.0, 2.0, 0.5, Some(&mut manager));

                // Check that the state was only reset once.
                assert_eq!(manager.num_detections[0], 1);
                assert!(sol.t.is_sorted());
                assert_eq!(*sol.t.last().unwrap(), 2.0);
                assert_eq!(*sol.y.last().unwrap(), 1.0);
            }
        }
    }

    #[test]
    fn test_solve_ivp_adaptive_reset_satisfies_tolerances() {
        // Solve dy/dt = -100y², starting from a very small state that is reset to 1 near t = 0.7.
        // The step size has to be reduced right after the reset.
        for method in all_methods() {
            let event = Event::new(|t: f64, _y: &f64| t * t - 0.49)
                .s(|_t: f64, _y: &f64| 1.0)
                .method(method)
                .termination(Termination::new(0));
            let mut manager = EventManager::new(vec![&event]);
            let f = |_t: f64, y: &f64| -100.0 * y * y;
            let sol = solve_ivp::<f64, RK45<Tight>>(&f, 0.0, &1e-9, 2.0, 0.5, Some(&mut manager));
            assert_eq!(manager.num_detections[0], 1);

            // Check every state after the reset against the analytical solution.
            let i_event = sol.y.iter().position(|&y| y == 1.0).unwrap();
            for (t, y) in sol.t.iter().zip(&sol.y).skip(i_event) {
                assert_equal_to_decimal!(*y, 1.0 / (1.0 + 100.0 * (t - sol.t[i_event])), 8);
            }
        }
    }

    #[test]
    fn test_solve_ivp_adaptive_bouncing_ball() {
        // Ball dropped from a height of 1 with unit gravity, bouncing with a restitution of 0.5.
        let event = Event::new(|_t: f64, y: &Vec<f64>| y[0])
            .direction(Direction::Decreasing)
            .s(|_t: f64, y: &Vec<f64>| vec![0.0, -0.5 * y[1]])
            .termination(Termination::new(4));
        let mut manager = EventManager::new(vec![&event]);
        let f = |_t: f64, y: &Vec<f64>| vec![y[1], -1.0];
        let sol =
            solve_ivp::<Vec<f64>, RK45>(&f, 0.0, &vec![1.0, 0.0], 10.0, 0.1, Some(&mut manager));

        // The first impact is at t = √2, and the next three arcs last √2, √2/2, and √2/4.
        assert_eq!(manager.num_detections[0], 4);
        assert_equal_to_decimal!(*sol.t.last().unwrap(), 2.75 * 2.0_f64.sqrt(), 13);

        // Check the speed right before the fourth impact.
        let v = sol.get_state_variable::<Vec<f64>>(&StateIndex::Vector(1));
        assert_equal_to_decimal!(*v.last().unwrap(), -(2.0_f64.sqrt()) / 8.0, 13);
    }
}
