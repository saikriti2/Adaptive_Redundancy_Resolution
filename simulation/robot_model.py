"""
Robot Model

CRB-NSR Controller

Context-Risk-Budgeted Null-Space Resolution
"""

import numpy as np

from config import (
    INITIAL_THETA,
    JOINT_MIN,
    JOINT_MAX
)

from robot.kinematics import (
    ForwardKinematics
)

from robot.jacobian import (
    Jacobian
)

from robot.manipulability import (
    ManipulabilityAnalyzer
)

from robot.pseudoinverse import (
    AdaptivePseudoinverse
)

from robot.nullspace import (
    NullSpaceController
)

from optimization.cost_function import (
    CostFunctions
)

from optimization.gradient import (
    ObjectiveGradients
)

from optimization.weight_update import (
    RiskBudgetAllocator
)


class Robot:

    def __init__(self):

        self.theta = np.array(

            INITIAL_THETA,

            dtype=float

        )

        # =====================================================
        # ROBOT MATHEMATICS
        # =====================================================

        self.fk = ForwardKinematics()

        self.jacobian_solver = Jacobian()

        self.manipulability = (

            ManipulabilityAnalyzer()

        )

        # =====================================================
        # JOINT LIMITS
        # =====================================================

        self.joint_min = np.array(

            JOINT_MIN,

            dtype=float

        )

        self.joint_max = np.array(

            JOINT_MAX,

            dtype=float

        )

        # =====================================================
        # COST FUNCTIONS
        # =====================================================

        self.cost_functions = CostFunctions(

            self.joint_min,

            self.joint_max

        )

        # =====================================================
        # GRADIENT SOLVER
        # =====================================================

        self.gradient_solver = ObjectiveGradients(

            self.joint_min,

            self.joint_max,

            self.manipulability,

            self.fk

        )

        # =====================================================
        # RISK BUDGET ALLOCATOR
        # =====================================================

        self.risk_allocator = (

            RiskBudgetAllocator()

        )

        # =====================================================
        # ADAPTIVE PSEUDOINVERSE
        # =====================================================

        self.pseudoinverse_solver = (

            AdaptivePseudoinverse()

        )

        # =====================================================
        # NULL-SPACE CONTROLLER
        # =====================================================

        self.nullspace_controller = (

            NullSpaceController(

                nullspace_gain=0.8

            )

        )

        # =====================================================
        # DIAGNOSTIC STATE
        # =====================================================

        self.last_risk_weights = {

            "singularity": 1.0 / 3.0,

            "joint_limits": 1.0 / 3.0,

            "obstacles": 1.0 / 3.0

        }

        self.last_damping = 0.02

        self.last_joint_velocity = np.zeros(

            len(

                self.theta

            )

        )

    # =========================================================
    # FORWARD KINEMATICS
    # =========================================================

    def get_positions(self):

        return self.fk.compute(

            self.theta

        )

    def get_end_effector(self):

        return self.fk.end_effector(

            self.theta

        )

    # =========================================================
    # JACOBIAN
    # =========================================================

    def get_jacobian(self):

        return self.jacobian_solver.compute(

            self.theta

        )

    # =========================================================
    # END-EFFECTOR VELOCITY
    # =========================================================

    def get_end_effector_velocity(

        self

    ):

        J = self.get_jacobian()

        joint_velocity = (

            self.last_joint_velocity

        )

        cartesian_velocity = (

            J

            @

            joint_velocity

        )

        return np.array(

            cartesian_velocity[:2],

            dtype=float

        )

    # =========================================================
    # MANIPULABILITY
    # =========================================================

    def get_manipulability(self):

        return self.manipulability.yoshikawa_index(

            self.theta

        )

    def get_minimum_singular_value(self):

        return self.manipulability.minimum_singular_value(

            self.theta

        )

    def get_condition_number(self):

        return self.manipulability.condition_number(

            self.theta

        )

    # =========================================================
    # SINGULARITY RISK
    # =========================================================

    def get_singularity_risk(self):

        sigma_min = (

            self.get_minimum_singular_value()

        )

        return self.cost_functions.manipulability_cost(

            sigma_min

        )

    # =========================================================
    # JOINT LIMIT RISK
    # =========================================================

    def get_joint_limit_risk(self):

        return self.cost_functions.joint_limit_risk(

            self.theta

        )

    # =========================================================
    # ADAPTIVE JOINT VELOCITY
    # =========================================================

    def compute_adaptive_joint_velocity(

        self,

        desired_cartesian_velocity,

        obstacle=None,

        dt=None

    ):

        # dt is used only to let the risk allocator estimate how
        # fast each risk is CHANGING (Contribution 5: risk-trend
        # anticipation). If the caller doesn't pass it, fall back
        # to the simulation's configured timestep so existing
        # call sites keep working unchanged.
        if dt is None:

            from config import DT as _DEFAULT_DT

            dt = _DEFAULT_DT

        # =====================================================
        # 1. CURRENT JACOBIAN
        # =====================================================

        J = self.get_jacobian()

        # =====================================================
        # 2. CURRENT SINGULARITY STATE
        # =====================================================

        sigma_min = (

            self.get_minimum_singular_value()

        )

        singularity_risk = (

            self.get_singularity_risk()

        )

        # =====================================================
        # 3. JOINT LIMIT RISK
        # =====================================================

        joint_limit_risk = (

            self.get_joint_limit_risk()

        )

        # =====================================================
        # 4. CURRENT ROBOT VELOCITY
        # =====================================================

        robot_velocity = (

            self.get_end_effector_velocity()

        )

        # =====================================================
        # 5. PREDICTIVE OBSTACLE RISK
        # =====================================================

        obstacle_risk = 0.0

        if obstacle is not None:

            obstacle_data = (

                obstacle.compute_risk(

                    self.get_end_effector(),

                    robot_velocity

                )

            )

            obstacle_risk = (

                obstacle_data["combined"]

            )

        # =====================================================
        # 6. DYNAMIC RISK BUDGET
        # =====================================================

        weights = (

            self.risk_allocator.compute_weights(

                singularity_risk,

                joint_limit_risk,

                obstacle_risk,

                dt=dt

            )

        )

        # =====================================================
        # 7. ADAPTIVE PSEUDOINVERSE
        # =====================================================

        J_pinv, damping = (

            self.pseudoinverse_solver.compute(

                J,

                sigma_min

            )

        )

        # =====================================================
        # 8. BLENDED NULL-SPACE GRADIENT
        # =====================================================

        objective_gradient = (

            self.gradient_solver.blended_gradient(

                self.theta,

                weights,

                obstacle,

                robot_velocity

            )

        )

        # =====================================================
        # 9. FINAL JOINT VELOCITY
        # =====================================================

        joint_velocity = (

            self.nullspace_controller.compute(

                J,

                J_pinv,

                desired_cartesian_velocity,

                objective_gradient

            )

        )

        # =====================================================
        # 10. STORE VELOCITY
        # =====================================================

        self.last_joint_velocity = (

            np.array(

                joint_velocity,

                dtype=float

            )

        )

        # =====================================================
        # 11. STORE DIAGNOSTICS
        # =====================================================

        self.last_risk_weights = weights

        self.last_damping = damping

        return joint_velocity

    # =========================================================
    # UPDATE ROBOT
    # =========================================================

    def update(

        self,

        joint_velocity,

        dt

    ):

        self.last_joint_velocity = (

            np.array(

                joint_velocity,

                dtype=float

            )

        )

        self.theta += (

            joint_velocity

            *

            dt

        )

        self.apply_joint_limits()

    # =========================================================
    # SET ANGLES
    # =========================================================

    def set_angles(

        self,

        theta

    ):

        self.theta = np.array(

            theta,

            dtype=float

        )

        self.apply_joint_limits()

    # =========================================================
    # JOINT LIMIT ENFORCEMENT
    # =========================================================

    def apply_joint_limits(self):

        self.theta = np.clip(

            self.theta,

            self.joint_min,

            self.joint_max

        )