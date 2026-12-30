"""The adaptive discrete choice and the virtual trick of the Python driver,
the rules the iteration states of the C++ integrands follow
(NLOIterationState)."""

import numpy as np


class DiscreteChoice:
    """The adaptive choice of one of count options (the FKS configuration), as
    MC_integer of MadFKS: probabilities proportional to the mean absolute
    integrand of each option, mixed with the uniform choice by floor, so
    that every option keeps being sampled. The integrand of an option is the
    part of the weight that depends on the choice (for FKS the event and its
    counter-events, without the n-body part) times the probability of its
    choice."""

    def __init__(self, count, floor=0.1):
        self.probabilities = np.full(count, 1.0 / count)
        self.floor = floor
        self.sums = np.zeros(count)
        self.counts = np.zeros(count)

    def sample(self, rng, points):
        index = rng.choice(len(self.probabilities), size=points, p=self.probabilities)
        return index, 1.0 / self.probabilities[index]

    def add(self, index, integrands):
        n = len(self.probabilities)
        self.sums += np.bincount(index, weights=np.abs(integrands), minlength=n)
        self.counts += np.bincount(index, minlength=n)

    def adapt(self):
        seen = self.counts > 0
        if not seen.any():
            return
        target = np.zeros_like(self.sums)
        target[seen] = self.sums[seen] / self.counts[seen]
        if target.sum() > 0:
            target /= target.sum()
            uniform = np.full_like(target, 1.0 / len(target))
            self.probabilities = (1 - self.floor) * target + self.floor * uniform
        self.sums[:] = 0.0
        self.counts[:] = 0.0


class VirtualTrick:
    """The virtual on a fraction of the points of a channel (the virtual
    trick of MadFKS): where it is evaluated (V - r B) / f, plus r B
    everywhere, with r the average of V / B per NLO order over all iterations
    so far and B the sum of the Born orders.

    NLOIterationState has in place of r B the features of
    virtual_approximation times the coefficients of their fit to V, which
    coefficients holds after adapt (adapted over the points of add, the
    weights of its least squares those of the LO)."""

    def __init__(self, orders, fraction, min_fraction):
        self.ratios = np.zeros(orders)
        self.fraction = fraction
        self.min_fraction = min_fraction
        self.coefficients = None
        self.points = []

    def inputs(self, virtual, born, evaluated):
        approximation = self.ratios[None, :] * born.sum(1)[:, None]
        residual = np.where(
            evaluated[:, None], (virtual - approximation) / self.fraction, 0.0
        )
        return approximation + residual, approximation

    def add(self, virtual, features, evaluated):
        """The outputs of a generator integrand, all with the LO weight, that of
        the first feature, the Born."""
        used = evaluated & (features[:, 0] != 0)
        self.points.append((virtual[used], features[used]))

    def fit(self):
        """The coefficients per NLO order and feature, those of the ratios alone
        for few points or where the other features do not help."""
        virtual, features = (np.concatenate(v) for v in zip(*self.points))
        weight = np.abs(features[:, 0])
        x, y = features / features[:, :1], virtual / features[:, :1]
        self.ratios = (weight[:, None] * y).sum(0) / weight.sum()
        constant = np.zeros((y.shape[1], x.shape[1]))
        constant[:, 0] = self.ratios
        points = weight.sum() ** 2 / (weight**2).sum()
        if points < x.shape[1] + 1:
            return constant
        norm = np.sqrt((weight[:, None] * x**2).sum(0))
        # the ridge as further rows of the least squares
        ridge = np.full(len(norm), 0.3 / points + 1e-12)
        ridge[0] = 1e-12
        rows = np.sqrt(weight)[:, None]
        keep = norm > 0
        matrix = np.concatenate(
            [rows * x[:, keep] / norm[keep], np.diag(np.sqrt(ridge[keep]))]
        )
        target = np.concatenate([rows * y, np.zeros((keep.sum(), y.shape[1]))])
        fit = np.zeros_like(constant)
        fit[:, keep] = np.linalg.lstsq(matrix, target, rcond=None)[0].T / norm[keep]
        better = self.residual(fit) * points < self.residual(constant) * (
            points - x.shape[1]
        )
        return fit if better else constant

    def residual(self, coefficients):
        """The squares of V / B minus its approximation, times the LO weight."""
        virtual, features = (np.concatenate(v) for v in zip(*self.points))
        difference = virtual - features @ coefficients.T
        return (difference**2 / np.abs(features[:, :1])).sum()

    def adapt(self, error_virtual, error_total):
        before = self.coefficients
        if before is None:
            before = np.zeros((len(self.ratios), self.points[0][1].shape[1]))
        self.coefficients = self.fit()
        residual = self.residual(before)
        if residual > 0:
            gain = self.residual(self.coefficients) / residual
            error_virtual *= min(gain, 1.0) ** 0.5
        if error_total > 0:
            factor = max(min(2.0 * error_virtual / error_total, 2.0), 0.25)
            self.fraction = max(min(self.fraction * factor, 1.0), self.min_fraction)
