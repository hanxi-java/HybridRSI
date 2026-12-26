"""EvoInfer gate v2 and sequential paired decisions, independent of the engine.

Adapted from yangforever17/EvoInfer, framework/evo/judge_gate.py and
orchestrator.py. Estimate noise locally instead of importing GPU constants.
"""
from dataclasses import asdict, dataclass
from math import isfinite, sqrt
from statistics import fmean, stdev


SPLITS = ("dev", "holdout")
METRICS = ("decode", "e2e")
KEYS = tuple(f"{s}.{m}" for s in SPLITS for m in METRICS)


def _finite(x):
    return type(x) in (int, float) and isfinite(x)


@dataclass(frozen=True)
class Gate:
    tau: float = .5
    hard: float = 1.
    max_flip_frac: float = .02
    max_soft_frac: float = .001

    def __post_init__(self):
        if not (all(_finite(v) for v in asdict(self).values()) and 0 < self.tau < self.hard
                and 0 <= self.max_flip_frac <= 1 and 0 <= self.max_soft_frac <= 1):
            raise ValueError("invalid logit gate")

    def check(self, gaps):
        if not gaps or any(not _finite(g) or g < 0 for g in gaps):
            raise ValueError("expected finite nonnegative reference gaps")
        n = len(gaps)
        flips = sum(0 < g <= self.tau for g in gaps)
        soft = sum(self.tau < g <= self.hard for g in gaps)
        hard = sum(g > self.hard for g in gaps)
        return dict(tokens=n, near_tie_flips=flips, soft_violations=soft, violations=hard,
                    max_gap=max(gaps), passed=(hard == 0 and flips <= n * self.max_flip_frac
                                              and soft <= n * self.max_soft_frac))


def gains(parent, candidate):
    for arm in (parent, candidate):
        if set(arm) != set(KEYS) or any(not _finite(x) or x <= 0 for x in arm.values()):
            raise ValueError("incomplete or invalid throughput")
    ratios = {k: candidate[k] / parent[k] - 1 for k in KEYS}
    if not all(_finite(x) for x in ratios.values()):
        raise ValueError("invalid paired gain")
    return ratios


def calibrate(null, minimum=.03):
    """A/A pairs estimate drift and the SD of one paired relative gain."""
    if len(null) < 3 or not _finite(minimum) or not 0 <= minimum < 1:
        raise ValueError("need >= 3 null pairs and a valid gain floor")
    result = {}
    for k in KEYS:
        xs = [pair[k] for pair in null]
        if any(not _finite(x) for x in xs):
            raise ValueError("invalid null experiment")
        bias, sd = fmean(xs), stdev(xs)
        threshold = max(minimum, abs(bias) + 2 * sd)
        if threshold >= 1:
            raise ValueError("unstable A/A measurements")
        result[k] = dict(mean=bias, sd=sd, threshold=threshold)
    return result


def decide(pairs, noise, primary=METRICS):
    """Return the mean verdict and whether +/- one SE can change acceptance."""
    if not pairs or not primary or not set(primary) <= set(METRICS):
        raise ValueError("missing measurements or invalid primary metric")
    mean = {k: fmean(p[k] for p in pairs) for k in KEYS}
    se = {k: noise[k]["sd"] / sqrt(len(pairs)) for k in KEYS}
    if any(not _finite(x) for x in (*mean.values(), *se.values())):
        raise ValueError("invalid estimates")

    def verdict(sign):
        shifted = {k: mean[k] + sign * se[k] for k in KEYS}
        if any(shifted[k] < -noise[k]["threshold"] for k in KEYS):
            return "rejected_regression"
        targets = [[f"{s}.{m}" for m in primary] for s in SPLITS]
        if all(any(shifted[k] > noise[k]["threshold"] for k in group) for group in targets):
            return "accepted"
        if all(max(shifted[k] for k in group) > .005 for group in targets):
            return "pooled"
        return "no_gain"

    return dict(verdict=verdict(0), mean_gain=mean, standard_error=se,
                uncertain=verdict(1) == "accepted" and verdict(-1) != "accepted")
