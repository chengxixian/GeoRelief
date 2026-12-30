# SPDX-License-Identifier: GPL-3.0-or-later
"""Local RGB-D pose refinement. Depth, focal lengths and metric scale stay fixed."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from scipy.spatial.transform import Rotation


def _rays(xy, K, depth):
    uv = np.rint(xy).astype(np.int32)
    u = np.clip(uv[:, 0], 0, depth.shape[1] - 1)
    v = np.clip(uv[:, 1], 0, depth.shape[0] - 1)
    z = depth[v, u].astype(np.float64)
    norm = (xy.astype(np.float64) + 0.5 - K[:2, 2]) / K.diagonal()[:2]
    return np.column_stack((norm * z[:, None], z))


def _features(kf, tau):
    if kf.intrinsic is None:
        return None
    K = np.asarray(kf.intrinsic, dtype=np.float64)
    if not np.isfinite(K).all() or np.min(K.diagonal()[:2]) <= 0:
        return None
    depth = kf.pointmap.numpy()[..., 2]
    if min(depth.shape) < 48:
        return None
    conf = kf.confidence.numpy()
    valid = np.isfinite(depth) & (depth > 0.05) & np.isfinite(conf) & (conf >= tau)
    # Exclude depth discontinuities, where the nearest depth can be on a different surface.
    z = np.where(valid, depth, 0).astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    valid &= cv2.dilate(z, kernel) - cv2.erode(z, kernel) < 0.09 * z
    rgb = kf.image_rgb_01.numpy()
    grey = np.rint(76.245*rgb[0] + 149.685*rgb[1] + 29.07*rgb[2]).clip(0, 255).astype(np.uint8)
    corners = cv2.goodFeaturesToTrack(grey, 650, 0.005, max(4, min(depth.shape)/70),
                                      mask=valid.astype(np.uint8), blockSize=5)
    if corners is None or len(corners) < 30:
        return None
    xy = corners.reshape(-1, 2)
    return grey, K, depth, valid, xy, _rays(xy, K, depth)


def _pairs(a, b, A, B):
    grey, K, _, _, x, X = a
    dest, L, depth, mask, _, _ = b
    if grey.shape != dest.shape:
        return
    h, w = grey.shape
    T = np.linalg.solve(B, A)
    pt = X @ T[:3, :3].T + T[:3, 3]
    q = pt @ L.T
    guess = q[:, :2] / np.maximum(q[:, 2:], 1e-6) - 0.5
    ok = (pt[:, 2] > 0.05) & (guess >= 2).all(1) & (guess < (w-3, h-3)).all(1)
    if ok.sum() < 20:
        return
    x, X, pt, guess = x[ok], X[ok], pt[ok], guess[ok]
    opts = dict(winSize=(15, 15), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03))
    y, fwd, error = cv2.calcOpticalFlowPyrLK(grey, dest, x, guess.astype(np.float32), **opts)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(dest, grey, y, x.copy(), **opts)
    good = (fwd.ravel() == 1) & (rev.ravel() == 1) & (error.ravel() < 24)
    good &= (np.linalg.norm(back-x, axis=1) < 0.8) & (np.linalg.norm(guess-y, axis=1) < 0.06*max(w,h))
    good &= (y >= 2).all(1) & (y < (w-3,h-3)).all(1)
    y, x, X, pt = y[good], x[good], X[good], pt[good]
    u, v = np.rint(y).astype(np.int32).T
    Y = _rays(y, L, depth)
    good = mask[v, u] & (np.abs(pt[:, 2] - Y[:, 2]) < 0.18 * pt[:, 2])
    if good.sum() < 20:
        return
    x, X, y, Y = x[good], X[good], y[good], Y[good]
    bins = (x[:, 0]*4/w).astype(int) + 4*(x[:, 1]*4/h).astype(int)
    if len(np.unique(bins)) < 4:
        return
    return X, y.astype(np.float64)+0.5, Y, x.astype(np.float64)+0.5


def _project(A, B, X, target, K, jac=False):
    ray = X @ A[:3, :3].T
    delta = ray + (A[:3, 3] - B[:3, 3])
    M = K @ np.linalg.inv(B[:3, :3])
    q = delta @ M.T
    iz = 1. / np.maximum(q[:, 2:], 1e-6)
    uv = q[:, :2] * iz
    residual = uv - target
    if not jac:
        return np.linalg.norm(residual, axis=1)
    d = (M[:2] - uv[:, :, None] * M[2]) * iz[:, :, None]
    J = np.concatenate((d, np.cross(ray[:, None], d), -d, -np.cross(delta[:, None], d)), axis=2)
    return residual, J


def _solve(poses, pairs, gravity):
    n = len(poses)
    current = poses.copy()
    shift = np.zeros((n, 6), np.float64)
    depth = [[] for _ in poses]
    for i,j,X,_,_ in pairs:
        depth[i].append(np.median(X[:, 2])*np.linalg.norm(poses[i, :3, 0]))
    scale = np.array([np.median(z) if z else 1. for z in depth])
    axis = np.eye(3)
    if gravity is not None:
        g = np.asarray(gravity).reshape(3)
        axis = np.outer(g, g) / max(g @ g, 1e-12)
    # Camera-centred increments. When calibrated, restrict rotation to yaw so
    # refinement cannot undo the IMU gravity lock. No Sim3 scale degrees of freedom.
    weights = np.tile([1., 1., 1., 1., 1., 1.], (n, 1))
    weights[:, :3] = scale[:, None]
    weights[0] = 0.
    blocks = [np.r_[6*i:6*i+6, 6*j:6*j+6] for i,j,*_ in pairs]
    idx = np.asarray(blocks)
    row = np.repeat(idx, 12, axis=1).ravel()
    col = np.tile(idx, (1,12)).ravel()
    reg = np.tile([75.**2]*3 + [110.**2]*3, n)
    for _ in range(4):
        H = []
        rhs = -reg * shift.ravel()
        for indices, (i,j,X,uv,K) in zip(blocks, pairs):
            # Every fifth correspondence is reserved for independent acceptance.
            train = np.arange(len(X)) % 5 != 0
            r, J = _project(current[i], current[j], X[train], uv[train], K, True)
            J[:, :, 3:6] = J[:, :, 3:6] @ axis
            J[:, :, 9:12] = J[:, :, 9:12] @ axis
            J *= weights.ravel()[indices]
            w = 1. / (len(r) * (1. + np.sum(r*r, axis=1)/25.))
            Jw = (J * w[:, None, None]).reshape(-1, 12).T
            H.append(Jw @ J.reshape(-1, 12))
            rhs[indices] -= Jw @ r.ravel()
        mat = coo_matrix((np.asarray(H).ravel(), (row, col)), shape=(n*6,n*6)).tocsc()
        mat.setdiag(mat.diagonal() + reg)
        step = spsolve(mat, rhs).reshape(n,6)
        if not np.isfinite(step).all():
            return poses
        shift += step
        for columns, bound in ((slice(0,3), .035), (slice(3,6), np.deg2rad(2.0))):
            vec = shift[:,columns]
            vec /= np.maximum(1., np.linalg.norm(vec, axis=1, keepdims=True)/bound)
        delta = weights * shift
        current[:, :3, :3] = Rotation.from_rotvec(delta[:,3:]).as_matrix() @ poses[:, :3, :3]
        current[:, :3, 3] = poses[:, :3, 3] + delta[:,:3]
        if np.max(np.abs(step)) < 1.e-5:
            break
    return current


def _recover_isolated(a, b, A, B, gravity):
    """Re-anchor an untracked view only with widely distributed, bidirectional support."""
    from scipy.optimize import least_squares

    if a is None or b is None or a[0].shape != b[0].shape:
        return None
    orb = cv2.ORB_create(nfeatures=1800, fastThreshold=10, edgeThreshold=13)
    key_a, da = orb.detectAndCompute(a[0], a[3].astype(np.uint8))
    key_b, db = orb.detectAndCompute(b[0], b[3].astype(np.uint8))
    if da is None or db is None or min(len(da), len(db)) < 100:
        return None
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    def matches(x, y):
        return {(m.queryIdx, m.trainIdx) for m,n in matcher.knnMatch(x, y, k=2)
                if m.distance < .76*n.distance}
    reverse = matches(db, da)
    links = sorted((i,j) for i,j in matches(da, db) if (j,i) in reverse)
    if len(links) < 100:
        return None
    x = np.array([key_a[i].pt for i,_ in links])
    y = np.array([key_b[j].pt for _,j in links])
    h,w = a[0].shape
    for uv in (x,y):
        if len(np.unique((uv[:,0]*4/w).astype(int) + 4*(uv[:,1]*4/h).astype(int))) < 7:
            return None
    X, Y = _rays(x, a[1], a[2]), _rays(y, b[1], b[2])
    test = np.arange(len(x)) % 5 == 0
    train = ~test
    z = float(np.median(Y[train,2]) * np.linalg.norm(B[:3,0]))
    if z <= 0 or not np.isfinite(z):
        return None
    axis = np.eye(3)
    if gravity is not None:
        g = np.asarray(gravity).reshape(3)
        axis = (g / max(np.linalg.norm(g), 1e-9))[:,None]

    def candidate(step):
        pose = B.copy()
        pose[:3,3] += z * step[:3]
        pose[:3,:3] = Rotation.from_rotvec(axis @ step[3:]).as_matrix() @ B[:3,:3]
        return pose

    def residual(step, sel):
        pose = candidate(step)
        def project(src, dst, points, uv, K):
            T = np.linalg.solve(dst, src)
            q = (points[sel] @ T[:3,:3].T + T[:3,3]) @ K.T
            return q[:,:2] / np.maximum(q[:,2:],1e-6) - (uv[sel]+.5)
        return np.column_stack((project(A, pose, X, y, b[1]), project(pose, A, Y, x, a[1]))).ravel()

    initial = np.zeros(3 + axis.shape[1])
    if np.median(np.linalg.norm(residual(initial, train).reshape(-1,2), axis=1)) < 8.:
        return None
    result = least_squares(residual, initial, args=(train,), loss="soft_l1", f_scale=4., max_nfev=24)
    if (not result.success or np.linalg.norm(result.x[:3]) > .18 or
            np.linalg.norm(result.x[3:]) > np.deg2rad(5)):
        return None
    # Require improvement in both directions on points excluded from the solve.
    def heldout(step):
        return np.linalg.norm(residual(step, test).reshape(-1,2,2), axis=2)
    old, new = heldout(initial), heldout(result.x)
    limit = np.minimum(.5*np.median(old, axis=0), 6.)
    if (np.all(np.median(new, axis=0) < limit) and
            np.all(np.quantile(new, .9, axis=0) < 12.) and
            np.mean(new < old) >= .85):
        return candidate(result.x)
    return None


def refine_poses(ids, keyframes, poses, tau=0.10, gravity=None, cancelled=lambda: False):
    """Return a candidate plus validation stats. No mutation on rejection or interruption."""
    if len(ids) < 3:
        return {}, {}
    mats = np.stack([poses[k] for k in ids]).astype(np.float64)
    if not np.isfinite(mats).all() or np.any(np.linalg.det(mats[:, :3, :3]) <= 1e-12):
        return {}, {}
    pairs = []
    recent = {}
    for j,k in enumerate(ids):
        if cancelled():
            return {}, {}
        b = _features(keyframes[k], tau)
        recent[j] = b
        recent.pop(j-3, None)
        for i in range(max(0,j-2),j):
            if recent[i] is None or b is None:
                continue
            m = _pairs(recent[i], b, mats[i], mats[j])
            if m is not None:
                X, y, Y, x = m
                pairs.extend(((i,j,X,y,b[1]),(j,i,Y,x,recent[i][1])))
    if len(pairs) < 4 or cancelled():
        return {}, {}
    proposal = _solve(mats, pairs, gravity)
    if cancelled():
        return {}, {}
    def evaluate(P):
        return np.array([np.median(_project(P[i], P[j], X[::5], uv[::5], K))
                         for i,j,X,uv,K in pairs])
    old, new = evaluate(mats), evaluate(proposal)
    # Avoid trading global drift or a newly misaligned area for a lower mean error.
    accepted = (np.isfinite(new).all() and np.median(new) < 0.97*np.median(old)
                and np.quantile(new, .9) <= np.quantile(old,.9) + .15
                and np.mean(new > old+1.0) <= 0.10 and np.max(new - old) < 4.0)
    stats = dict(pairs=len(pairs)//2, before=float(np.median(old)), after=float(np.median(new)),
                 p90=float(np.quantile(new,.9)), worst=float(np.max(new-old)), accepted=bool(accepted))
    if not accepted:
        return {}, stats
    # Optical flow cannot follow large jumps. A descriptor-based estimate may
    # fill an isolated gap, but must never move a camera used by the joint solve.
    linked = {i for i, *_ in pairs}
    recovered = 0
    for j in range(1, len(ids)):
        if j in linked:
            continue
        if cancelled():
            return {}, {}
        a = _features(keyframes[ids[j-1]], tau)
        b = _features(keyframes[ids[j]], tau)
        corrected = _recover_isolated(a, b, proposal[j-1], proposal[j], gravity)
        if corrected is not None:
            proposal[j] = corrected
            recovered += 1
    stats["recovered"] = recovered
    return dict(zip(ids,proposal)), stats
