import numpy as np


class DH:

    @staticmethod
    def transform(theta, a):
        """
        2D homogeneous transformation matrix.

        theta : joint angle
        a : link length
        """

        c = np.cos(theta)
        s = np.sin(theta)

        T = np.array([
            [c, -s, a * c],
            [s,  c, a * s],
            [0,  0, 1]
        ])

        return T