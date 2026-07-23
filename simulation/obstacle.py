import numpy as np


class MovingObstacle:

    def __init__(
        self,
        position,
        velocity,
        radius=0.12,
        safe_distance=0.45,
        prediction_horizon=2.0
    ):

        self.position = np.array(
            position,
            dtype=float
        )

        self.velocity = np.array(
            velocity,
            dtype=float
        )

        self.radius = radius

        self.safe_distance = safe_distance

        self.prediction_horizon = prediction_horizon

        self.last_risk = {

            "distance": 0.0,

            "closing_velocity": 0.0,

            "prediction": 0.0,

            "time_to_collision": 0.0,

            "combined": 0.0

        }

    # =====================================================
    # UPDATE OBSTACLE
    # =====================================================

    def update(
        self,
        dt
    ):

        self.position = (

            self.position

            +

            self.velocity * dt

        )

    # =====================================================
    # TIME OF CLOSEST APPROACH
    # =====================================================

    def time_of_closest_approach(

        self,

        robot_position,

        robot_velocity

    ):

        robot_position = np.array(

            robot_position,

            dtype=float

        )

        robot_velocity = np.array(

            robot_velocity,

            dtype=float

        )

        relative_position = (

            self.position

            -

            robot_position

        )

        relative_velocity = (

            self.velocity

            -

            robot_velocity

        )

        velocity_squared = np.dot(

            relative_velocity,

            relative_velocity

        )

        if velocity_squared < 1e-12:

            return self.prediction_horizon

        time = -np.dot(

            relative_position,

            relative_velocity

        ) / velocity_squared

        time = max(

            0.0,

            min(

                time,

                self.prediction_horizon

            )

        )

        return time

    # =====================================================
    # PREDICTED CLOSEST DISTANCE
    # =====================================================

    def predicted_closest_distance(

        self,

        robot_position,

        robot_velocity

    ):

        robot_position = np.array(

            robot_position,

            dtype=float

        )

        robot_velocity = np.array(

            robot_velocity,

            dtype=float

        )

        time = self.time_of_closest_approach(

            robot_position,

            robot_velocity

        )

        predicted_robot_position = (

            robot_position

            +

            robot_velocity * time

        )

        predicted_obstacle_position = (

            self.position

            +

            self.velocity * time

        )

        return np.linalg.norm(

            predicted_obstacle_position

            -

            predicted_robot_position

        )

    # =====================================================
    # RISK COMPUTATION
    # =====================================================

    def compute_risk(

        self,

        robot_position,

        robot_velocity

    ):

        robot_position = np.array(

            robot_position,

            dtype=float

        )

        robot_velocity = np.array(

            robot_velocity,

            dtype=float

        )

        relative_position = (

            self.position

            -

            robot_position

        )

        relative_velocity = (

            self.velocity

            -

            robot_velocity

        )

        center_distance = np.linalg.norm(

            relative_position

        )

        surface_distance = max(

            center_distance

            -

            self.radius,

            0.0

        )

        # -------------------------------------------------
        # DISTANCE RISK
        # -------------------------------------------------

        distance_risk = np.clip(

            (

                self.safe_distance

                -

                surface_distance

            )

            /

            self.safe_distance,

            0.0,

            1.0

        )

        # -------------------------------------------------
        # CLOSING VELOCITY
        # -------------------------------------------------

        if center_distance > 1e-12:

            unit_direction = (

                relative_position

                /

                center_distance

            )

            closing_velocity = -np.dot(

                relative_velocity,

                unit_direction

            )

        else:

            closing_velocity = 0.0

        closing_velocity_risk = np.clip(

            closing_velocity

            /

            0.1,

            0.0,

            1.0

        )

        # -------------------------------------------------
        # PREDICTED DISTANCE
        # -------------------------------------------------

        predicted_distance = (

            self.predicted_closest_distance(

                robot_position,

                robot_velocity

            )

        )

        predicted_surface_distance = max(

            predicted_distance

            -

            self.radius,

            0.0

        )

        prediction_risk = np.clip(

            (

                self.safe_distance

                -

                predicted_surface_distance

            )

            /

            self.safe_distance,

            0.0,

            1.0

        )

        # -------------------------------------------------
        # TIME TO COLLISION
        # -------------------------------------------------

        tca = self.time_of_closest_approach(

            robot_position,

            robot_velocity

        )

        if (

            predicted_surface_distance

            <

            self.safe_distance

        ):

            time_to_collision_risk = np.clip(

                (

                    self.prediction_horizon

                    -

                    tca

                )

                /

                self.prediction_horizon,

                0.0,

                1.0

            )

        else:

            time_to_collision_risk = 0.0

        # -------------------------------------------------
        # COMBINED RISK
        # -------------------------------------------------

        combined_risk = (

            0.25 * distance_risk

            +

            0.20 * closing_velocity_risk

            +

            0.35 * prediction_risk

            +

            0.20 * time_to_collision_risk

        )

        self.last_risk = {

            "distance": distance_risk,

            "closing_velocity": closing_velocity_risk,

            "prediction": prediction_risk,

            "time_to_collision": time_to_collision_risk,

            "combined": combined_risk

        }

        return self.last_risk