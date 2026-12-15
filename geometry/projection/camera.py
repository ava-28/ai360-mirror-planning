import numpy as np

# Pinhole model of the fixed MuJoCo camera.
# MuJoCo cameras look down their local -z axis with +y up, and euler angles are in
# degrees, applied in x-y-z order (intrinsic). Pixel (row i, col j) has its centre
# at (j + 0.5, i + 0.5), rows going down.


def euler_to_matrix(euler_deg):
    a, b, c = np.radians(euler_deg)
    Rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    Ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    Rz = np.array([[np.cos(c), -np.sin(c), 0], [np.sin(c), np.cos(c), 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


class Camera:
    def __init__(self, pos, euler, fovy, size=256):
        self.pos = np.array(pos, dtype=float)
        self.R = euler_to_matrix(euler)   # columns = camera axes in world frame
        self.size = size
        self.f = (size / 2) / np.tan(np.radians(fovy) / 2)

    @classmethod
    def from_metadata(cls, cam, size=256):
        return cls(cam["pos"], cam["euler"], cam["fovy"], size)

    def project(self, points):
        """world points (N, 3) -> pixel coords (N, 2), depth (N,)"""
        p = (np.asarray(points) - self.pos) @ self.R
        depth = -p[:, 2]
        u = self.size / 2 + self.f * p[:, 0] / depth
        v = self.size / 2 - self.f * p[:, 1] / depth
        return np.stack([u, v], axis=1), depth

    def pixel_to_floor(self, uv):
        """pixel coords (N, 2) -> floor points (N, 2) on z = 0, plus a mask of rays that hit it"""
        uv = np.asarray(uv, dtype=float)
        x = (uv[:, 0] - self.size / 2) / self.f
        y = -(uv[:, 1] - self.size / 2) / self.f
        rays = np.stack([x, y, -np.ones(len(uv))], axis=1) @ self.R.T
        hits = rays[:, 2] < 0
        t = np.full(len(uv), np.nan)
        t[hits] = -self.pos[2] / rays[hits, 2]
        return (self.pos + t[:, None] * rays)[:, :2], hits
