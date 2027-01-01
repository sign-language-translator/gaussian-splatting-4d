"""An anatomical hand fitted to all cameras over a whole run of frames.

Bone lengths are fixed (measured per person and hand, from the data) and each of
the four long fingers bends in one plane: a knuckle that bends and spreads, and
two hinge joints. The ring and little finger side of the palm can cup. Joints
stay within human ranges; unusual but possible angles cost a little, so they
appear when the cameras consistently show them.
What is left is smoothed over time on the joint angles; all frames are solved
together, so a change is believed when the cameras keep supporting it.

Points are in MediaPipe's order: wrist, thumb (4), then index, middle, ring,
pinky (MCP, PIP, DIP, TIP).
"""
import numpy as np
from scipy.linalg import solveh_banded

PALM = [0, 1, 5, 9, 13, 17]                      # points that move as one rigid body
FINGERS = [5, 9, 13, 17]                         # MCP of each long finger

# parameters of one frame: rotation step, position, 4x(spread, mcp, pip, dip),
# thumb (two directions, twist, mcp, ip, mcp sideways), palm cup (ring, pinky),
# then a 2D offset per camera
ROT, POS, ANG, THUMB, CUP = slice(0, 3), slice(3, 6), slice(6, 22), slice(22, 28), slice(28, 30)
PIP, DIP = slice(8, 22, 4), slice(9, 22, 4)
NQ = 30
DEG = np.pi / 180

# Human joint ranges, in degrees, per long finger (spread, knuckle, middle, tip),
# thumb (two directions, twist, mcp, ip, mcp sideways) and palm cup (ring, pinky).
# Inside FREE every angle costs the same. Between FREE and LIMIT a pose needs the
# cameras to insist on it. Beyond LIMIT it is practically excluded.
FREE_LOW = np.r_[np.tile([-18, -15, 0, -5], 4), [-60, -60, -60, -5, -10, -8], [0, 0]] * DEG
FREE_HIGH = np.r_[np.tile([18, 95, 110, 80], 4), [60, 60, 60, 65, 80, 8], [12, 20]] * DEG
LOW = np.r_[np.tile([-30, -30, -10, -10], 4), [-75, -75, -90, -20, -35, -20], [-5, -5]] * DEG
HIGH = np.r_[np.tile([30, 100, 115, 90], 4), [75, 75, 90, 80, 95, 20], [20, 30]] * DEG
REST = np.r_[np.tile([0, 20, 25, 15], 4), [0, 0, 0, 15, 15, 0], [0, 0]] * DEG
# weak: only decides what the cameras cannot see well
REST_SIGMA = np.r_[np.tile([25, 80, 80, 80], 4), [60, 60, 45, 60, 60, 12], [10, 12]] * DEG
# the tip joint normally bends along with the middle one: free within this much
TIP_SLACK = 25 * DEG


# how much each quantity normally changes its velocity between two frames at 30 fps
ACC_ROT, ACC_POS, ACC_OFFSET_PX = 0.27, 0.008, 1.5
ACC_ANG = np.r_[np.tile([6, 9, 10, 10], 4), [6, 6, 6, 9, 9, 6], [4, 4]] * DEG


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _rodrigues(w):
    """rotation matrices for rotation vectors (..., 3)"""
    a = np.linalg.norm(w, axis=-1)[..., None, None]
    a = np.maximum(a, 1e-12)
    K = np.zeros(w.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -w[..., 2], w[..., 1], -w[..., 0]
    K = K - np.swapaxes(K, -1, -2)
    K = K / a
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def _kabsch(source, target):
    """rotation taking centred `source` onto centred `target` (both (..., N, 3))"""
    U, _, Vt = np.linalg.svd(np.swapaxes(target, -1, -2) @ source)
    U[..., :, -1] *= np.sign(np.linalg.det(U @ Vt))[..., None]
    return U @ Vt


class Hand:
    """shape of one person's hand: palm template and finger bone lengths"""

    def __init__(self, X, lengths, side):
        """X: (frames,21,3) rough per frame fits, lengths: the (a, b) bones to
        measure. Lengths come from the fits, which agree with the cameras, not
        from MediaPipe's own hand size, which can be far off."""
        lengths = {(a, b): float(np.median(np.linalg.norm(X[:, a] - X[:, b], axis=1)))
                   for a, b in lengths}
        self.flex = 1.0 if side == "right" else -1.0
        frames = np.stack([self._palm_frame(x) for x in X])                     # world <- palm
        palm = np.einsum("tni,tij->tnj", X[:, PALM] - X[:, :1], frames)
        T = np.median(palm, axis=0)
        for _ in range(3):                                                      # Procrustes
            c = palm - palm.mean(1, keepdims=True)
            R = _kabsch(np.broadcast_to(T - T.mean(0), c.shape), c)
            T = np.median(c @ R, axis=0)
            T = T - T[0]
        self.template = T                                                       # (6,3)
        chain = lambda first: [lengths[(i, i + 1)] for i in range(first, first + 3)]
        self.bones = np.array([chain(m) for m in FINGERS])                      # (4,3)
        self.thumb = np.array(chain(1))
        n = np.array([0.0, 0.0, self.flex])
        base = self.template[2:]                                                # four MCPs
        self.d = _unit(base * [1, 1, 0])                                        # finger rest
        self.side_axis = _unit(np.cross(n, self.d))
        self.normal = n
        # thumb: rest direction from the data, bending towards the little finger side
        first = np.einsum("tni,tij->tnj", X[:, [2]] - X[:, [1]], frames)[:, 0]
        self.t0 = _unit(np.median(first, axis=0))
        bend = np.array([-1.0, 0.0, self.flex])
        self.t1 = _unit(bend - self.t0 * (bend @ self.t0))
        self.t2 = np.cross(self.t0, self.t1)

    def _palm_frame(self, x):
        y = _unit(x[9] - x[0])
        a = x[5] - x[17]
        a = _unit(a - y * (a @ y))
        return np.stack([a, y, np.cross(a, y)], axis=1)

    def rotation(self, x):
        """palm rotation of one rough fit"""
        p = x[PALM] - x[PALM].mean(0)
        return _kabsch(self.template - self.template.mean(0), p)

    # ------------------------------------------------------------ forward model
    def points(self, q, R0):
        """(F,30+) parameters and (F,3,3) base rotations -> (F,21,3)"""
        F = len(q)
        R = R0 @ _rodrigues(q[:, ROT])
        local = np.zeros((F, 21, 3))
        palm = np.tile(self.template, (F, 1, 1))
        cup = q[:, CUP]                                  # ring and pinky metacarpals
        for j, k in enumerate((4, 5)):
            reach = np.linalg.norm(self.template[k, :2])
            palm[:, k, :2] *= np.cos(cup[:, j])[:, None]
            palm[:, k, 2] += self.flex * reach * np.sin(cup[:, j])
        local[:, PALM] = palm
        ang = q[:, ANG].reshape(F, 4, 4)
        n = self.normal
        d = (np.cos(ang[..., :1]) * self.d + np.sin(ang[..., :1]) * self.side_axis)
        bend = np.cumsum(ang[..., 1:], axis=2)                                  # (F,4,3)
        seg = (np.cos(bend)[..., None] * d[:, :, None, :]
               + np.sin(bend)[..., None] * n) * self.bones[None, :, :, None]
        chain = palm[:, 2:][:, :, None, :] + np.cumsum(seg, axis=2)
        for i, m in enumerate(FINGERS):
            local[:, m + 1:m + 4] = chain[:, i]
        a, b, twist, g1, g2, side = np.moveaxis(q[:, THUMB], 1, 0)
        # metacarpal direction, then the two hinge joints in one plane
        u = _unit(self.t0 + np.tan(np.clip(a, -1.3, 1.3))[:, None] * self.t1
                  + np.tan(np.clip(b, -1.3, 1.3))[:, None] * self.t2)
        h = self.t1 - u * (u @ self.t1)[:, None]
        h = _unit(h)
        h = np.cos(twist)[:, None] * h + np.sin(twist)[:, None] * np.cross(u, h)
        p = self.template[1] + u * self.thumb[0]
        local[:, 2] = p
        across = np.cross(u, h)
        out = np.cos(side)[:, None] * u + np.sin(side)[:, None] * across
        for i, total in enumerate((g1, g1 + g2)):
            p = p + (np.cos(total)[:, None] * out + np.sin(total)[:, None] * h) * self.thumb[i + 1]
            local[:, 3 + i] = p
        return q[:, None, POS] + local @ np.swapaxes(R, 1, 2)

    def angles_of(self, x, R):
        """finger angles of a rough fit, as a starting point"""
        local = (x - x[0]) @ R
        q = REST.copy()
        for i, m in enumerate(FINGERS):
            seg = _unit(np.diff(local[m:m + 4], axis=0))
            flat = seg[0] - self.normal * (seg[0] @ self.normal)
            q[4 * i] = np.arctan2(flat @ self.side_axis[i], flat @ self.d[i])
            d = np.cos(q[4 * i]) * self.d[i] + np.sin(q[4 * i]) * self.side_axis[i]
            bend = np.arctan2(seg @ self.normal, seg @ d)
            q[4 * i + 1:4 * i + 4] = np.diff(np.r_[0, bend])
        u = _unit(local[2] - local[1])
        along = max(u @ self.t0, 0.3)
        q[16] = np.arctan((u @ self.t1) / along)
        q[17] = np.arctan((u @ self.t2) / along)
        return np.clip(q, LOW, HIGH)


# ---------------------------------------------------------------- sequence fit
def fit_sequence(cams, hand, rough, views, anchors, dt_ms, smoothing=1.0, sigma_px=5.0,
                 sigma_shape=0.02, sigma_anchor=0.025, sigma_offset=10.0, iterations=25):
    """one unbroken run of frames.

    rough: (T,21,3) per frame fits (start values); views: per frame the list of
    (camera, uv, centred shape, _, weight) used by that fit; anchors: (T,3) body
    wrist. Returns (T,21,3)."""
    T, C = len(rough), len(cams.names)
    n = NQ + 2 * C
    uv, shape = np.zeros((T, C, 21, 2)), np.zeros((T, C, 21, 3))
    W = np.zeros((T, C))
    for t, frame in enumerate(views):
        for c, u, s, _, w in frame:
            uv[t, c], shape[t, c], W[t, c] = u, s, w
    px = np.array([cams.px(c) for c in range(C)])
    R0 = np.stack([hand.rotation(x) for x in rough])
    for t in range(1, T):                       # a palm does not turn half around in a frame
        step = np.arccos(np.clip((np.trace(R0[t - 1].T @ R0[t]) - 1) / 2, -1, 1))
        if step > 2.0:
            R0[t] = R0[t - 1]
    q = np.zeros((T, n))
    q[:, POS] = rough[:, 0]
    for t in range(T):
        q[t, 6:NQ] = np.r_[hand.angles_of(rough[t], R0[t])]

    rate = (dt_ms / (1000 / 30)) ** 2 / smoothing               # allowed change per frame
    acc = np.r_[np.full(9, ACC_ROT), np.full(3, ACC_POS), ACC_ANG] * rate
    acc_all = np.r_[acc, np.repeat(ACC_OFFSET_PX * px, 2)]
    end = 12 + NQ - 6                           # rotation (9) + position, then angles
    groups = [range(0, 12)] + [range(12 + 4 * i, 16 + 4 * i) for i in range(4)] \
        + [range(28, 34), range(34, end), range(end, end + 2 * C)]

    def features(q):                            # what is smoothed over time
        R = R0 @ _rodrigues(q[:, ROT])
        return np.c_[R.reshape(T, 9), q[:, POS], q[:, 6:NQ], q[:, NQ:]] / acc_all

    def data(q):                                # everything that concerns one frame
        X = hand.points(q, R0)
        r2 = np.zeros((T, C, 21, 2))
        r3 = np.zeros((T, C, 21, 3))
        centred = X - X.mean(1, keepdims=True)
        for c in range(C):
            Xc = X @ cams.R[c].T + cams.t[c]
            p = Xc[..., :2] / np.maximum(Xc[..., 2:], 0.05) * cams.f[c] + cams.centre[c]
            r2[:, c] = (p + q[:, None, NQ + 2 * c:NQ + 2 * c + 2] - uv[:, c]) / (sigma_px * px[c])
            r3[:, c] = (centred - shape[:, c]) / sigma_shape
        a = q[:, 6:NQ]
        other = np.c_[(X[:, 0] - anchors) / sigma_anchor,
                      q[:, NQ:] / (sigma_offset * np.repeat(px, 2)),
                      (a - REST) / REST_SIGMA,
                      np.maximum(a - FREE_HIGH, 0) / (10 * DEG),
                      np.maximum(FREE_LOW - a, 0) / (10 * DEG),
                      np.maximum(a - HIGH, 0) / (2 * DEG),
                      np.maximum(LOW - a, 0) / (2 * DEG),
                      np.maximum(np.abs(q[:, DIP] - 0.67 * q[:, PIP]) - TIP_SLACK, 0) / (8 * DEG)]
        return r2, r3, other

    def weights(r2, r3):                        # robust: outlying points count less
        w2 = W[..., None] / (1 + (r2 ** 2).sum(-1) / 4)
        w3 = W[..., None] / (1 + (r3 ** 2).sum(-1) / 9)
        return np.sqrt(w2)[..., None], np.sqrt(w3)[..., None]

    def flat(r2, r3, other, s2, s3):
        return np.c_[(r2 * s2).reshape(T, -1), (r3 * s3).reshape(T, -1), other]

    def time_weights(g):
        if T < 3:
            return np.zeros((0, g.shape[1]))
        d2 = g[2:] - 2 * g[1:-1] + g[:-2]
        w = np.ones_like(d2)
        for cols in groups:                     # a finger that really moves is let go
            cols = list(cols)
            level = np.sqrt((d2[:, cols] ** 2).mean(1, keepdims=True))
            w[:, cols] = 1 / np.sqrt(1 + (level / 1.5) ** 2)
        return w

    def cost(q, s2, s3, wt):
        r2, r3, other = data(q)
        g = features(q)
        total = (flat(r2, r3, other, s2, s3) ** 2).sum()
        if T >= 3:
            total += (wt * (g[2:] - 2 * g[1:-1] + g[:-2]) ** 2).sum()
        return total

    lam, eps = 1e-3, 1e-6
    for _ in range(iterations):
        r2, r3, other = data(q)
        g = features(q)
        s2, s3 = weights(r2, r3)
        wt = time_weights(g)
        r = flat(r2, r3, other, s2, s3)
        J, G = np.zeros((T, r.shape[1], n)), np.zeros((T, g.shape[1], n))
        for j in range(n):                      # frames are independent: perturb all at once
            qj = q.copy()
            qj[:, j] += eps
            J[:, :, j] = (flat(*data(qj), s2, s3) - r) / eps
            G[:, :, j] = (features(qj) - g) / eps
        H = np.zeros((T, 3, n, n))              # H[t, k] is the block (t, t+k)
        grad = np.einsum("tmi,tm->ti", J, r)
        H[:, 0] = np.swapaxes(J, 1, 2) @ J
        if T >= 3:
            d2 = g[2:] - 2 * g[1:-1] + g[:-2]
            stencil = (1.0, -2.0, 1.0)
            for a in range(3):
                WG = wt[:, :, None] * G[a:T - 2 + a]
                grad[a:T - 2 + a] += stencil[a] * np.einsum("tmi,tm->ti", WG, d2)
                for b in range(a, 3):
                    H[a:T - 2 + a, b - a] += stencil[a] * stencil[b] * (
                        np.swapaxes(WG, 1, 2) @ G[b:T - 2 + b])
        width = min(3 * n, T * n) - 1
        upper = np.zeros((width + 1, T * n))
        i, j = np.indices((n, n))
        for k in range(min(3, T)):
            row, col = i, k * n + j
            keep = col >= row
            for t in range(T - k):
                upper[(width + row - col)[keep], t * n + col[keep]] = H[t, k][keep]
        base = cost(q, s2, s3, wt)
        while True:
            damped = upper.copy()
            damped[width] *= 1 + lam
            damped[width] += 1e-6
            step = -solveh_banded(damped, grad.ravel()).reshape(T, n)
            if cost(q + step, s2, s3, wt) < base or lam > 1e4:
                break
            lam *= 8
        if lam > 1e4:
            break
        q = q + step
        lam = max(lam / 4, 1e-4)
        if np.abs(step[:, :NQ]).max() < 2e-3:
            break
    return hand.points(q, R0)
