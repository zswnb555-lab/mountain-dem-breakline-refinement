"""Terrain-constrained refinement of a fixed valley cross-section."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ValleyRule:
    aperture_m: float = 30.
    minimum_outer_grade: float = .055
    minimum_grade_jump: float = .14
    minimum_gain: float = .35
    minimum_depth_m: float = .8
    floor_grade_ratio: float = .35
    fit_allowance_m: float = .15
    working_grid_m: float = 8.
    max_height_adjustment_m: float = 2.
    minimum_image_contrast: float = 1.35
    widths_m: tuple = (0., 8., 16., 24., 32.)


def averaged_hinge(distance, aperture):
    distance = np.asarray(distance, dtype=float)
    if aperture == 0.:
        return np.maximum(distance, 0.)
    right = np.maximum(distance + aperture/2., 0.)
    left = np.maximum(distance - aperture/2., 0.)
    return (right**2 - left**2)/(2.*aperture)


def fixed_depth(x, z, centre=0., shoulder_distance=24.):
    locations = [centre - shoulder_distance, centre, centre + shoulder_distance]
    a, b, c = np.interp(locations, x, z)
    return float(min(a, c) - b)


class ValleyBank:
    """Use the input terrain to justify a V-shaped or broad-bottom candidate."""
    def __init__(self, stations, centres, rule=ValleyRule()):
        self.x = np.asarray(stations, dtype=float)
        self.rule = rule
        if self.x.ndim != 1 or len(self.x) < 9 or not np.all(np.diff(self.x) > 0.):
            raise ValueError("Use at least nine distinct ordered station coordinates.")
        self.centres = np.repeat(np.asarray(centres, dtype=float), len(rule.widths_m))
        self.widths = np.tile(rule.widths_m, len(centres))
        if not self.centres.size or not np.isfinite(self.centres).all():
            raise ValueError("A finite candidate search interval is required.")
        self.left, self.right = self.centres - self.widths/2., self.centres + self.widths/2.
        flank = rule.working_grid_m
        self.interior = (self.left >= self.x[0] + flank) & (self.right <= self.x[-1] - flank)
        line = np.column_stack((np.ones(len(self.x)), self.x - self.x.mean()))
        self.linear = line @ np.linalg.pinv(line)
        basis = np.broadcast_to(line[None], (len(self.centres), len(self.x), 2))
        left, right = (self.x[None] - value[:, None] for value in (self.left, self.right))
        self.smeared = np.concatenate((basis, np.stack((
            averaged_hinge(left, rule.aperture_m), averaged_hinge(right, rule.aperture_m)), axis=-1)), axis=-1)
        self.enhancement = np.stack((averaged_hinge(left, 0.) - self.smeared[..., 2],
                                     averaged_hinge(right, 0.) - self.smeared[..., 3]), axis=-1)
        self.inverse = np.linalg.pinv(self.smeared)

    def evaluate(self, data):
        z = np.asarray(data, dtype=float)
        if z.shape != self.x.shape or not np.isfinite(z).all():
            raise ValueError("Each terrain source needs a finite value at every station.")
        response = z - z.mean()
        coeff = self.inverse @ response
        loss = np.mean(np.square(response - np.einsum("kij,kj->ki", self.smeared, coeff)), axis=1)
        straight = float(np.mean((response - self.linear @ response)**2))
        gain = 1. - loss/max(straight, 1.e-12)
        b, a, c = (coeff[:, j] for j in (1, 2, 3))
        right, floor = b+a+c, b+a
        rule = self.rule
        outer = (b <= -rule.minimum_outer_grade) & (right >= rule.minimum_outer_grade)
        broad = (a > 0.) & (c > 0.) & (abs(floor) <= rule.floor_grade_ratio*np.minimum(-b, right))
        depths = np.asarray([fixed_depth(self.x, z, centre) for centre in self.centres])
        admissible = (self.interior & outer & (a+c >= rule.minimum_grade_jump)
                      & ((self.widths == 0.) | broad) & (gain >= rule.minimum_gain) & (depths >= rule.minimum_depth_m))
        return coeff, np.sqrt(loss), admissible

    def sharpen(self, coarse, fab, peer=None):
        coarse, fab = np.asarray(coarse, dtype=float), np.asarray(fab, dtype=float)
        current, anchor, supported = self.evaluate(coarse)
        shape, companion, has_companion = self.evaluate(fab)
        valid = supported & has_companion
        fits = [anchor, companion]
        coefficients = [current, shape]
        if peer is not None:
            independent, distance, has_peer = self.evaluate(peer)
            coefficients.append(independent)
            fits.append(distance)
            valid &= has_peer
        heights = np.median(np.stack(coefficients), axis=0)
        # An extra shoulder must compensate for the inherited terrain fit allowance.
        fit_cost = np.max(fits, axis=0)
        ranking = fit_cost + (self.widths > 0.)*self.rule.fit_allowance_m
        options = []
        for k in np.flatnonzero(valid):
            requested = self.enhancement[k] @ heights[k, 2:]
            requested = requested - np.interp(self.x, self.x[[0, -1]], requested[[0, -1]])
            maximum = float(np.max(abs(requested)))
            if maximum <= 1.e-8:
                continue
            step = min(1., self.rule.max_height_adjustment_m/maximum)
            curve = coarse + step*requested
            relief_gain = fixed_depth(self.x, curve, self.centres[k]) - fixed_depth(self.x, coarse, self.centres[k])
            if relief_gain <= 1.e-8:
                continue
            np.testing.assert_array_equal(curve[[0, -1]], coarse[[0, -1]])
            assert float(np.max(abs(curve - coarse))) <= self.rule.max_height_adjustment_m + 1.e-9
            options.append(dict(index=int(k), centre_m=float(self.centres[k]), width_m=float(self.widths[k]),
                                shoulders_m=[float(self.left[k]), float(self.right[k])], cost_m=float(ranking[k]),
                                input_fit_m=float(fit_cost[k]),
                                max_edit_m=step*maximum, estimated_depth_gain_m=relief_gain, curve_m=curve.tolist()))
        return sorted(options, key=lambda q: (q["cost_m"], q["max_edit_m"], q["centre_m"]))

    def width_ambiguous(self, options):
        if not options:
            return False
        preferred = options[0]
        if preferred["width_m"] != 0.:
            return False
        return any(item["width_m"] >= 2.*self.rule.working_grid_m
                   and abs(item["centre_m"] - preferred["centre_m"]) <= self.rule.working_grid_m
                   and item["input_fit_m"] + 1.e-9 < preferred["input_fit_m"]
                   for item in options)

    def optical(self, options, energy):
        """Rank at most one working-cell away on the same geometric budget."""
        if len(options) < 2 or energy is None:
            return None
        z = np.asarray(energy, dtype=float)
        if z.shape != self.x.shape or not np.isfinite(z).all() or np.min(z) < 0.:
            raise ValueError("Optical energy must be finite and nonnegative.")
        incumbent = options[0]
        background = max(float(np.median(z)), 1.e-8)
        displaced = [item for item in options if item["width_m"] == incumbent["width_m"]
                     and abs(item["centre_m"] - incumbent["centre_m"]) <= self.rule.working_grid_m
                     and item["cost_m"] <= incumbent["cost_m"] + self.rule.fit_allowance_m
                     and item["max_edit_m"] <= incumbent["max_edit_m"] + 1.e-9]
        if len(displaced) < 2:
            return None

        def strength(item):
            return float(min(np.interp(item["shoulders_m"], self.x, z))/background)

        chosen = min(displaced, key=lambda item: (-strength(item), item["cost_m"], item["max_edit_m"]))
        if strength(chosen) < self.rule.minimum_image_contrast or chosen["index"] == incumbent["index"]:
            return None
        return chosen


def synthetic_checks():
    x = np.arange(-40., 40.1, 4.)
    rule = ValleyRule()
    bank = ValleyBank(x, np.arange(-16., 17., 4.), rule)
    results = {}
    for bounds in ((4., 4.), (-12., 12.)):
        def function(aperture):
            return (200. - .19*x + .19*averaged_hinge(x-bounds[0], aperture)
                    + .19*averaged_hinge(x-bounds[1], aperture))
        truth = function(0.)
        blurred = function(rule.aperture_m)
        chosen = bank.sharpen(blurred, blurred + 3., blurred - 2.)[0]
        assert len(chosen["curve_m"]) == len(x)
        assert chosen["shoulders_m"] == list(bounds)
        np.testing.assert_allclose(chosen["curve_m"], truth, rtol=0., atol=1.e-7)
        results[str(bounds)] = dict(centre_m=chosen["centre_m"], width_m=chosen["width_m"],
                                    max_edit_m=chosen["max_edit_m"], rms_m=float(np.std(truth - chosen["curve_m"])))
    # Terrain support cannot be supplied by an image edge on a planar section.
    planar, ridge = 190. + .12*x, 190. - .2*abs(x)
    assert not bank.sharpen(planar, planar) and not bank.sharpen(ridge, ridge)
    v = 200. + .38*averaged_hinge(x, rule.aperture_m) - .19*x
    assert not bank.sharpen(v, v, ridge)
    assert not bank.sharpen(v, planar)
    shallow_floor = 200. - .19*x + .19*averaged_hinge(x+8., 30.) + .19*averaged_hinge(x-8., 30.)
    assert bank.width_ambiguous(bank.sharpen(shallow_floor, shallow_floor))
    return results


if __name__ == "__main__":
    print(synthetic_checks())

