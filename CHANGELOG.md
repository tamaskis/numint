# Changelog

## 0.5.0

1. Added the `RK45` (Dormand-Prince) adaptive integration method.
1. Added the `Tolerances` trait and `DefaultTolerances` for configuring the error tolerances of adaptive integrators.
1. Added `Integrator::propagate_adaptive` (returns the step size taken and the suggested next step size) and `Integrator::IS_ADAPTIVE`. Both have defaults, so existing `Integrator` implementations are unaffected.
1. Added the required method `OdeState::state_indices`. The `impl_ode_state_for_*` macros implement it automatically, but manual `OdeState` implementations must add it.
1. Fixed `solve_ivp` sometimes detecting the same event twice when it occurred at (or within rounding error of) a sample time.

## 0.4.1

1. Fixed `solve_ivp` discarding state resets. Integration now restarts from the event (using the reset state, if there is one), and the sample time following an event is no longer dropped from the solution.
1. Fixed `RK3` only being first-order accurate for time-dependent ODEs (`k₃` was evaluated at `t + h/2` instead of `t + h`).
1. Fixed condition functions being evaluated with the time at the start of the step but the state at the end of the step. Both are now from the start of the step.
1. Fixed linear, left, and right event detection reporting events when the event function did not change sign.

## 0.4.0

1. Updated `linalg-traits` dependency from `0.18.0` to `0.24.0`.
1. Updated `numtest` dev dependency from `0.5.0` to `0.9.0`.
1. Removed unused `faer-traits` optional dependency.

## 0.3.0

1. Updated `linalg-traits` dependency from `0.14.0` to `0.18.0`.
1. Updated `nalgebra` optional dependency from `0.34.1` to `0.35.0`.
1. Updated `numtest` dev dependency from `0.4.1` to `0.5.0`.
1. Updated `faer` optional dependency from `0.24.0` to `0.24.4`.

## 0.2.0

1. Added event detection.
1. Renamed `IntegrationMethod` trait to `Integrator`.
1. Updated `linalg-traits` dependency from `0.9.1` to `0.14.0`.
1. Updated `nalgebra` optional dependency from `0.33.0` to `0.34.1`.
1. Updated `ndarray` optional dependency from `0.16.0` to `0.17.2`.
1. Updated `rootfinder` dependency from `0.3.0` to `0.5.1`.
1. Updated `numtest` dev dependency from `0.1.6` to `0.4.1`.
1. Added `faer` optional dependency at `0.24.0`.
1. Added `faer-traits` optional dependency at `0.24.0`.

## 0.1.2

1. Added remaining Runge-Kutta integration methods.

## 0.1.1

1. Added `RK4` integration method.

## 0.1.0

1. Initial release.