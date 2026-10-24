"""Small Bayesian Network Protocol v1, implemented with NumPy only.

12 observed variables, five states each, one fixed hand-designed DAG.
The protocol default alpha=1 uses Laplace smoothing. main.py explicitly
selects the validated uniform-ESS option for the reported optimized result.
"""
import numpy as np

FEATURE_NAMES = ('raw bbox width/height', 'raw Euler characteristic (8-connected)', 'cell(1,1) gradient normal 0 deg', 'cell(1,1) gradient normal 60 deg', 'cell(1,1) gradient normal 120 deg', 'cell(1,2) gradient normal 0 deg', 'cell(1,2) gradient normal 60 deg', 'cell(2,1) gradient normal 0 deg', 'cell(2,1) gradient normal 60 deg', 'cell(2,2) gradient normal 0 deg', 'cell(2,2) gradient normal 60 deg', 'cell(2,2) gradient normal 120 deg')
FEATURE_PARENTS = (None, None, 0, 0, 1, 2, 3, 2, 3, 5, 6, 4)
FEATURE_EDGES = np.array([[0.5, 0.7, 0.9, 1.0], [-1.5, -0.5, 0.5, 1.5], [0.025686939619481566, 0.04914010427892208, 0.09371649920940399, 0.1264518156647682], [0.06899378150701523, 0.10125469118356704, 0.1457967340946197, 0.17575549334287643], [0.009471471328288317, 0.02996392585337162, 0.07636854946613311, 0.11442441344261169], [0.033168502151966095, 0.0622910488396883, 0.10146741345524787, 0.1367583394050598], [0.022842771373689178, 0.05264355428516864, 0.10642471835017205, 0.134130622446537], [0.02900196369737387, 0.05409433394670486, 0.08854866772890091, 0.11465518102049826], [0.03034985214471817, 0.0536162443459034, 0.09280519634485244, 0.1273343965411186], [0.04916219413280487, 0.06831058487296104, 0.10155740827322006, 0.13314319550991058], [0.06695635318756103, 0.08887906223535537, 0.12699848264455796, 0.15594003200531006], [0.006709698121994735, 0.02472485154867172, 0.07023090496659279, 0.10545479357242583]], dtype=np.float64)
FEATURE_EDGES.setflags(write=False)
assert all(p is None or 0 <= p < i for i, p in enumerate(FEATURE_PARENTS))

def _images(X):
    X = np.asarray(X)
    if X.ndim != 2 or X.shape[1] != 784:
        raise ValueError('X must have shape (n_samples, 784)')
    if not np.issubdtype(X.dtype, np.number) or not np.isfinite(X).all():
        raise ValueError('X must contain finite numeric pixels')
    if np.any(X < 0) or np.any(X > 255):
        raise ValueError('Expected raw intensities in [0,255]')
    return X

def _bilinear(a, yy, xx):
    """Independently sample images, zero outside the 28x28 canvas."""
    yy, xx, _ = np.broadcast_arrays(yy, xx, np.zeros((len(a), 1, 1)))
    y0, x0 = np.floor(yy).astype(int), np.floor(xx).astype(int)
    dy, dx = yy-y0, xx-x0
    out = np.zeros(yy.shape, dtype=np.float32)
    n = np.arange(len(a))[:, None, None]
    for oy, ox, weight in ((0, 0, (1-dy)*(1-dx)), (0, 1, (1-dy)*dx),
                            (1, 0, dy*(1-dx)), (1, 1, dy*dx)):
        y, x = y0+oy, x0+ox
        valid = (y >= 0) & (y < 28) & (x >= 0) & (x < 28)
        out += (a[n, np.clip(y, 0, 27), np.clip(x, 0, 27)] * weight * valid).astype(np.float32)
    return out

def _moments(a, deskew):
    yy = np.arange(28)[None, :, None]
    xx = np.arange(28)[None, None, :]
    mass = a.sum(axis=(1, 2))
    denom = np.maximum(mass, 1e-12)
    cy = (a * yy).sum(axis=(1, 2)) / denom
    cx = (a * xx).sum(axis=(1, 2)) / denom
    cy, cx = np.where(mass > 0, cy, 13.5), np.where(mass > 0, cx, 13.5)
    ry, rx = yy-cy[:, None, None], xx-cx[:, None, None]
    mu02 = (a*ry**2).sum(axis=(1, 2))
    mu11 = (a*ry*rx).sum(axis=(1, 2))
    skew = np.clip(np.divide(mu11, mu02, out=np.zeros_like(mu11), where=mu02 > 1e-8), -1, 1) if deskew else np.zeros(len(a))
    return _bilinear(a, yy-13.5+cy[:, None, None],
                     xx-13.5+cx[:, None, None]+skew[:, None, None]*(yy-13.5))

def euler8(ink):
    """Euler characteristic = #8-connected objects - #4-connected holes.

    The local 2x2 formula uses counts of one-pixel, three-pixel and diagonal
    two-pixel configurations: (Q1-Q3-2*Qd)/4. Padding preserves border topology.
    """
    a = np.pad(ink, ((0,0),(1,1),(1,1)))
    p, q, r, s = a[:,:-1,:-1], a[:,:-1,1:], a[:,1:,:-1], a[:,1:,1:]
    count = p.astype(np.int8)+q+r+s
    diagonal = (p&s&~q&~r)|(q&r&~p&~s)
    number = ((count == 1).sum(axis=(1,2))-(count == 3).sum(axis=(1,2))-2*diagonal.sum(axis=(1,2)))/4
    return np.rint(number).astype(int)


def normalize_images(X):
    """Bounding-box stretch to 20x20, center of mass, then moment deskew.

    Returns float32 arrays in [0,1], shape (n,28,28). Raw intensities >25.5
    define the bounding box. Out-of-canvas bilinear samples are zero.
    """
    X = _images(X)
    output = np.empty((len(X), 28, 28), dtype=np.float32)
    for start in range(0, len(X), 512):
        a = X[start:start+512].astype(np.float32).reshape(-1, 28, 28)/255
        ink = a > .1
        rows, cols = ink.any(axis=2), ink.any(axis=1)
        top, left = rows.argmax(axis=1), cols.argmax(axis=1)
        bottom = 27-rows[:, ::-1].argmax(axis=1)
        right = 27-cols[:, ::-1].argmax(axis=1)
        width, height = right-left+1, bottom-top+1
        yy = top[:, None, None]+(np.arange(28)[None, :, None]-4+.5)*height[:, None, None]/20-.5
        xx = left[:, None, None]+(np.arange(28)[None, None, :]-4+.5)*width[:, None, None]/20-.5
        a = _bilinear(a, yy, xx)
        a[:, :4] = 0
        a[:, 24:] = 0
        a[:, :, :4] = 0
        a[:, :, 24:] = 0
        a = _moments(a, True)
        output[start:start+len(a)] = a
    return output


def _direction_features(images):
    """Four 14x14 cells x three unsigned gradient-normal channels.

    Centers are 0,60,120 degrees. Angular votes interpolate linearly with
    circular wrap-around. All twelve channel energies share one L1 norm.
    """
    n = len(images)
    values = np.empty((n, 12), dtype=np.float64)
    bounds = np.array([0, 14, 28])
    for start in range(0, n, 512):
        a = images[start:start+512]
        pad = np.pad(a, ((0, 0), (1, 1), (1, 1)))
        gx = (pad[:, 1:-1, 2:]-pad[:, 1:-1, :-2])*.5
        gy = (pad[:, 2:, 1:-1]-pad[:, :-2, 1:-1])*.5
        magnitude = np.hypot(gx, gy)
        angles = np.mod(np.arctan2(gy, gx), np.pi)*3/np.pi
        lower = np.floor(angles).astype(int) % 3
        fraction = angles-np.floor(angles)
        weights = np.stack([magnitude*((lower == b)*(1-fraction)+((lower+1) % 3 == b)*fraction)
                            for b in range(3)], axis=-1)
        denom = np.maximum(weights.sum(axis=(1, 2, 3)), 1e-12)
        for r in range(2):
            for c in range(2):
                block = weights[:, bounds[r]:bounds[r+1], bounds[c]:bounds[c+1], :].sum(axis=(1, 2))/denom[:, None]
                offset = (r*2+c)*3
                values[start:start+len(a), offset:offset+3] = block
    return values


def _raw_shape_features(X):
    """Aspect and Euler characteristic measured BEFORE geometric deformation."""
    result = np.empty((len(X), 2), dtype=np.float64)
    for start in range(0, len(X), 512):
        a = X[start:start+512].astype(float).reshape(-1, 28, 28)/255
        ink = a > .1
        rows, cols = ink.any(axis=2), ink.any(axis=1)
        height = 28-rows.argmax(axis=1)-rows[:, ::-1].argmax(axis=1)
        width = 28-cols.argmax(axis=1)-cols[:, ::-1].argmax(axis=1)
        result[start:start+len(a), 0] = np.where(ink.any(axis=(1, 2)), width/height, 0)
        result[start:start+len(a), 1] = euler8(a > .5)
    return result


def _continuous_features(X):
    X = _images(X)
    direction = _direction_features(normalize_images(X))
    raw_shape = _raw_shape_features(X)
    # Replace original channel indices 5 and 8 with two global shape variables.
    keep = [0, 1, 2, 3, 4, 6, 7, 9, 10, 11]
    return np.column_stack((raw_shape, direction[:, keep]))


def extract_features(X):
    """Raw (n,784) images -> 12 discrete observed features, states 0..4.

    Bin edges are frozen from training-only model selection. No labels,
    test statistics, or previously fitted model are needed for this function.
    An exact boundary value enters the higher bin (searchsorted side=right).
    """
    values = _continuous_features(X)
    F = np.empty(values.shape, dtype=np.int64)
    for i in range(12):
        F[:, i] = np.searchsorted(FEATURE_EDGES[i], values[:, i], side='right')
    return F


class BayesNetClassifier:
    def __init__(self, alpha: float = 1.0):
        """alpha=1.0 gives protocol-default Laplace smoothing.

        For the validated optimized model, set smoothing='ess_uniform' and
        equivalent_sample_size=50.0 before fit, as main.py does explicitly.
        In that mode the effective total prior budget is alpha * ESS.
        """
        if not np.isfinite(alpha) or alpha <= 0:
            raise ValueError('alpha must be finite and positive')
        self.alpha = float(alpha)
        self.smoothing = 'laplace'
        self.equivalent_sample_size = 50.0

    def fit(self, X, y):
        F = extract_features(X)
        y = np.asarray(y)
        if y.shape != (len(F),) or not len(y) or not np.isin(y, np.arange(10)).all():
            raise ValueError('Expected nonempty integer labels 0..9, one per image')
        if self.smoothing not in ('laplace', 'ess_uniform'):
            raise ValueError('smoothing must be laplace or ess_uniform')
        self.smoothing_ = self.smoothing
        self.eta_ = float(self.equivalent_sample_size)*self.alpha
        if not np.isfinite(self.eta_) or self.eta_ <= 0:
            raise ValueError('equivalent_sample_size must be finite and positive')
        y = y.astype(np.int64)
        self.classes_ = np.arange(10)
        self.parents_ = FEATURE_PARENTS
        self.class_count_ = np.bincount(y, minlength=10)
        prior_pseudo = self.alpha if self.smoothing_ == 'laplace' else self.eta_/10
        self.class_log_prior_ = np.log((self.class_count_+prior_pseudo)/(len(y)+10*prior_pseudo))
        self.cpt_, self.log_cpt_ = [], []
        for i, parent in enumerate(self.parents_):
            states = 1 if parent is None else 5
            p = np.zeros(len(F), dtype=int) if parent is None else F[:, parent]
            counts = np.bincount((y*states+p)*5+F[:, i], minlength=10*states*5).reshape(10, states, 5)
            pseudo = self.alpha if self.smoothing_ == 'laplace' else self.eta_/(10*states*5)
            table = (counts+pseudo)/(counts.sum(axis=-1, keepdims=True)+5*pseudo)
            self.cpt_.append(table)
            self.log_cpt_.append(np.log(table))
        return self

    def _log_joint(self, X):
        if not hasattr(self, 'log_cpt_'):
            raise RuntimeError('Call fit before prediction')
        F = extract_features(X)
        score = np.broadcast_to(self.class_log_prior_, (len(F), 10)).copy()
        for i, parent in enumerate(self.parents_):
            p = np.zeros(len(F), dtype=int) if parent is None else F[:, parent]
            score += self.log_cpt_[i][np.arange(10)[None, :], p[:, None], F[:, i, None]]
        return score

    def predict(self, X):
        return self._log_joint(X).argmax(axis=1)

    def predict_proba(self, X):
        score = self._log_joint(X)
        p = np.exp(score-score.max(axis=1, keepdims=True))
        return p/p.sum(axis=1, keepdims=True)
