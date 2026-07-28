"""
CRB-NSR Risk Budget Allocation

Phase 6.2 -> extended in Phase 6.4

Nonlinear Risk-Triggered Allocation + Risk-Trend Anticipation

The allocator converts the current environmental
and robot-state risks into adaptive null-space
priority weights.

CONTRIBUTION 1 (Context-Risk Budget Allocation):

    Each risk (singularity, joint-limit, obstacle) is
    nonlinearly amplified:

        A(R) = R + alpha * R^2 + beta * R^3

    then converted into a probability-like weight vector
    via a temperature-scaled softmax. This creates a smooth
    low-risk response while strongly reallocating priority
    toward whichever risk is currently most dangerous.

CONTRIBUTION 5 (Risk Trend-Aware Budget Allocation):

    The allocator does not only look at the CURRENT risk
    value -- it also tracks how quickly each risk has been
    RISING over recent timesteps (an exponentially smoothed
    derivative, dR/dt). A rapidly rising risk is treated as
    if it were already partly at its near-future value:

        anticipated_risk = current_risk + trend_gain * max(0, dR/dt)

    This lets the controller start reallocating priority
    toward a danger *before* the raw risk value itself has
    crossed into "critical" territory -- a proactive rather
    than purely reactive response -- without requiring any
    learning, forecasting model, or change to the rest of
    the CRB-NSR pipeline (it only changes what value gets
    fed into the existing amplify_risk() / softmax stage).

    Only RISING risk is anticipated (max(0, dR/dt)): a risk
    that is currently falling is not artificially boosted,
    since the danger is already receding.
"""

import numpy as np


class RiskBudgetAllocator:

    def __init__(
        self,
        alpha=1.5,
        beta=2.0,
        risk_floor=0.02,
        temperature=0.25,
        trend_gain=0.6,
        trend_smoothing=0.4,
    ):

        # =====================================================
        # NONLINEAR AMPLIFICATION PARAMETERS
        # =====================================================
        self.alpha = float(alpha)
        self.beta = float(beta)

        # =====================================================
        # SMALL RISK FLOOR
        # =====================================================
        self.risk_floor = float(risk_floor)

        # =====================================================
        # NORMALIZATION TEMPERATURE
        # =====================================================
        self.temperature = float(temperature)

        # =====================================================
        # RISK-TREND (ANTICIPATION) PARAMETERS
        # =====================================================
        # trend_gain: how strongly a RISING risk is anticipated.
        #   0.0 disables anticipation entirely (falls back to the
        #   original Phase 6.2 reactive-only behaviour).
        self.trend_gain = float(trend_gain)

        # trend_smoothing: exponential-moving-average factor in
        #   [0, 1] used to smooth the raw per-step derivative of
        #   each risk, so that single-step sensor/estimation
        #   noise does not cause the controller to over-react.
        #   Higher = more smoothing (slower to react to trend).
        self.trend_smoothing = float(np.clip(trend_smoothing, 0.0, 1.0))

        self._risk_names = ("singularity", "joint_limits", "obstacles")

        # Previous raw risk values, used to compute dR/dt.
        # None means "no history yet" (first call).
        self.previous_risks = None

        # Smoothed rate-of-change estimate for each risk (per second).
        self.risk_trends = {name: 0.0 for name in self._risk_names}

        # =====================================================
        # DIAGNOSTICS
        # =====================================================
        self.last_raw_risks = {name: 0.0 for name in self._risk_names}
        self.last_anticipated_risks = {name: 0.0 for name in self._risk_names}
        self.last_amplified_risks = {name: 0.0 for name in self._risk_names}
        self.last_weights = {name: 1.0 / 3.0 for name in self._risk_names}

    # =========================================================
    # NONLINEAR RISK AMPLIFICATION  (Contribution 1)
    # =========================================================

    def amplify_risk(self, risk):

        risk = float(np.clip(risk, 0.0, 1.0))

        amplified_risk = (
            risk
            + self.alpha * risk ** 2
            + self.beta * risk ** 3
        )

        return float(max(amplified_risk, 0.0))

    # =========================================================
    # RISK TREND ESTIMATION  (Contribution 5)
    # =========================================================

    def update_risk_trends(self, current_risks, dt):
        """
        Update the smoothed rate-of-change (per second) for each
        risk category, given the current raw risk values and the
        elapsed time step `dt`.

        Uses an exponential moving average (EMA) of the raw
        finite-difference derivative:

            raw_derivative   = (current - previous) / dt
            smoothed_trend   = (1 - s) * raw_derivative + s * previous_trend

        where s = self.trend_smoothing.

        Returns the updated smoothed trend dict.
        """

        dt = max(float(dt), 1e-6)

        if self.previous_risks is None:
            # First call: no history yet, trend is defined as zero.
            self.previous_risks = dict(current_risks)
            self.risk_trends = {name: 0.0 for name in self._risk_names}
            return self.risk_trends

        s = self.trend_smoothing

        for name in self._risk_names:
            raw_derivative = (
                (current_risks[name] - self.previous_risks[name]) / dt
            )
            self.risk_trends[name] = (
                (1.0 - s) * raw_derivative
                + s * self.risk_trends[name]
            )

        self.previous_risks = dict(current_risks)

        return self.risk_trends

    def anticipate_risk(self, risk, trend):
        """
        Combine a current risk value with its trend to produce an
        "anticipated" risk that the amplification/softmax stage
        actually reacts to. Only rising risk (trend > 0) increases
        the anticipated value -- falling risk is left untouched.
        """

        rising_component = max(0.0, trend)

        anticipated = risk + self.trend_gain * rising_component

        return float(np.clip(anticipated, 0.0, 1.0))

    # =========================================================
    # COMPUTE RISK WEIGHTS
    # =========================================================

    def compute_weights(
        self,
        singularity_risk,
        joint_limit_risk,
        obstacle_risk,
        dt=0.05,
    ):
        """
        dt : the elapsed simulation time step (seconds) since the
             last call. Needed to convert the change in risk into
             a proper per-second rate (dR/dt) for trend anticipation.
             Defaults to 0.05s (matches config.DT) so existing call
             sites that don't pass dt keep working unchanged.
        """

        # =====================================================
        # CLIP INPUT RISKS
        # =====================================================
        singularity_risk = float(np.clip(singularity_risk, 0.0, 1.0))
        joint_limit_risk = float(np.clip(joint_limit_risk, 0.0, 1.0))
        obstacle_risk = float(np.clip(obstacle_risk, 0.0, 1.0))

        current_risks = {
            "singularity": singularity_risk,
            "joint_limits": joint_limit_risk,
            "obstacles": obstacle_risk,
        }

        # =====================================================
        # STORE RAW RISKS
        # =====================================================
        self.last_raw_risks = dict(current_risks)

        # =====================================================
        # RISK TREND (Contribution 5)
        # =====================================================
        trends = self.update_risk_trends(current_risks, dt)

        anticipated_risks = {
            name: self.anticipate_risk(current_risks[name], trends[name])
            for name in self._risk_names
        }

        self.last_anticipated_risks = dict(anticipated_risks)

        # =====================================================
        # NONLINEAR AMPLIFICATION  (now applied to the
        # anticipated risk, not just the raw current risk)
        # =====================================================
        amplified = {
            name: self.amplify_risk(anticipated_risks[name])
            for name in self._risk_names
        }

        self.last_amplified_risks = dict(amplified)

        # =====================================================
        # RISK VECTOR
        # =====================================================
        amplified_vector = np.array(
            [amplified[name] for name in self._risk_names],
            dtype=float,
        )

        # =====================================================
        # ADD SMALL NUMERICAL FLOOR
        # =====================================================
        amplified_vector += self.risk_floor

        # =====================================================
        # TEMPERATURE NORMALIZATION
        # =====================================================
        scaled_vector = amplified_vector / max(self.temperature, 1e-8)

        # -----------------------------------------------------
        # NUMERICALLY STABLE SOFTMAX
        # -----------------------------------------------------
        scaled_vector -= np.max(scaled_vector)
        exponentials = np.exp(scaled_vector)
        denominator = np.sum(exponentials)

        if denominator < 1e-12:
            weights = np.ones(3)
            weights /= np.sum(weights)
        else:
            weights = exponentials / denominator

        # =====================================================
        # STORE WEIGHTS
        # =====================================================
        self.last_weights = {
            "singularity": float(weights[0]),
            "joint_limits": float(weights[1]),
            "obstacles": float(weights[2]),
        }

        return self.last_weights

    # =========================================================
    # GET LAST DIAGNOSTICS
    # =========================================================

    def get_diagnostics(self):

        return {
            "raw_risks": self.last_raw_risks,
            "risk_trends": dict(self.risk_trends),
            "anticipated_risks": self.last_anticipated_risks,
            "amplified_risks": self.last_amplified_risks,
            "weights": self.last_weights,
        }
