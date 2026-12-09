"""Construct endpoint-preserving curve pairs with equal fitted breakline offsets."""

import numpy as np


CAP_M = 2.0
TARGETS_M = np.arange(CAP_M, 0., -CAP_M / 8.)
POSITION_TOL_M = 1.e-5
NUMERICAL_TOL = 1.e-10


class HingeSearch:
    """Least-squares continuous hinge fit over the original knot-search interval."""

    def __init__(self, stations, knots):
        self.stations = np.asarray(stations, dtype=float)
        self.low, self.high = float(knots[0]), float(knots[-1])
        assert np.all(np.diff(self.stations) > 0.) and self.low < self.high
        design = np.column_stack((np.ones_like(self.stations), self.stations - self.stations.mean()))
        self.linear, _ = np.linalg.qr(design)
        inside = self.stations[(self.stations > self.low) & (self.stations < self.high)]
        self.edges = np.r_[self.low, inside, self.high]
        centers = .5 * (self.edges[:-1] + self.edges[1:])
        self.origin = self.residualize(np.maximum(self.stations - self.edges[:-1, None], 0.))
        self.derivative = self.residualize(-(self.stations > centers[:, None]).astype(float))
        self.aa = np.einsum("ij,ij->i", self.origin, self.origin)
        self.ab = np.einsum("ij,ij->i", self.origin, self.derivative)
        self.bb = np.einsum("ij,ij->i", self.derivative, self.derivative)

    def residualize(self, z):
        return z - (z @ self.linear) @ self.linear.T

    def fit(self, z):
        residual = self.residualize(np.asarray(z, dtype=float) - z[0])
        energy = float(residual @ residual)
        u, v = self.origin @ residual, self.derivative @ residual
        divisor = v * self.ab - u * self.bb
        stationary = np.divide(u * self.ab - v * self.aa, divisor, out=np.zeros_like(u), where=abs(divisor) > NUMERICAL_TOL)
        interior = (stationary > 0.) & (stationary < np.diff(self.edges))
        positions = np.sort(np.r_[self.edges, self.edges[:-1][interior] + stationary[interior]])
        hinge = self.residualize(np.maximum(self.stations - positions[:, None], 0.))
        norms = np.einsum("ij,ij->i", hinge, hinge)
        amplitude = (hinge @ residual) / norms
        improvement = np.square(amplitude) * norms
        chosen = int(np.argmax(improvement))
        mse = max(0., (energy - float(improvement[chosen])) / len(self.stations))
        gain = min(1., float(improvement[chosen]) / max(energy, 1.e-12))
        return dict(position_m=float(positions[chosen]), slope_change=float(amplitude[chosen]), mse=mse, gain=gain)

    def candidate_at(self, raw, proposal, target):
        """Solve the stationarity condition in the update fraction for a target knot."""
        if not self.low <= target <= self.high:
            return None
        hinge = self.residualize(np.maximum(self.stations - target, 0.))
        derivative = self.residualize(-(self.stations > target).astype(float))
        stationary = derivative * (hinge @ hinge) - hinge * (hinge @ derivative)
        delta = proposal - raw
        denom = float(delta @ stationary)
        if abs(denom) <= NUMERICAL_TOL:
            return None
        fraction = -float((raw - raw[0]) @ stationary) / denom
        if not 0. < fraction <= 1. + NUMERICAL_TOL:
            return None
        fraction = min(1., fraction)
        result = raw + fraction * delta
        fit = self.fit(result)
        if abs(fit["position_m"] - target) > POSITION_TOL_M:
            return None
        return result, fit, fraction


def candidates_for(search, raw, base, target, library, sources, shape_ok, grounds_ok):
    choices = []
    for nominal, proposal in sources:
        result = search.candidate_at(raw, library[nominal], target)
        if result is None:
            continue
        curve, fit, fraction = result
        if not shape_ok(base, fit, curve) or (grounds_ok is not None and not grounds_ok(base, fit)):
            continue
        rms = float(np.sqrt(np.mean(np.square(curve - raw))))
        choices.append((rms, proposal, nominal, curve, fit, fraction))
    if not choices:
        return None
    rms, _, nominal, curve, fit, fraction = min(choices, key=lambda t: t[:2])
    return dict(curve=curve, fit=fit, nominal_m=nominal, fraction=fraction, adjustment_rms_m=rms)


def realize_pair(search, library, origin, shape_ok, grounds_ok, use_all_legal=False):
    """Return one deterministic pair or fall back symmetrically to raw GLO."""
    raw = library[origin]
    base = search.fit(raw)
    if not {origin - CAP_M, origin + CAP_M} <= library.keys():
        return dict(status="missing_nominal_pair", target_m=0., base=base)
    sides = {}
    for direction in (-1, 1):
        sides[direction] = [(k, abs(k - origin)) for k in sorted(library) if (k - origin) * direction > 0.
                            and (use_all_legal or abs(k - origin) == CAP_M)]
    for magnitude in TARGETS_M:
        pair = {name: candidates_for(search, raw, base, base["position_m"] + direction*magnitude, library,
                                     sides[direction], shape_ok, grounds_ok)
                for direction, name in ((-1, "minus"), (1, "plus"))}
        if all(pair.values()):
            for branch in pair.values():
                np.testing.assert_allclose(branch["curve"][[0, -1]], raw[[0, -1]], rtol=0., atol=1.e-10)
                assert float(np.max(abs(branch["curve"] - raw))) <= CAP_M + NUMERICAL_TOL
            return dict(status="paired", target_m=float(magnitude), base=base, **pair)
    return dict(status="no_admissible_pair", target_m=0., base=base)
