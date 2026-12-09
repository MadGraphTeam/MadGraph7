"""Multi-channel weights, ported from src/kernels/multichannel.hpp."""

from ..dsl import Dim, F, generate, kernel, scan, where

n = Dim("n")


@kernel
def density_channel_weights(densities: F[n], mask: F[n]) -> {"channel_weights": F[n]}:
    # A density that is not a finite positive number (an inverse mapping that
    # failed) counts as zero: that channel cannot have produced the event.
    def step(i, norm, mask_count):
        density = densities[i]
        masked = mask[i] > 0.0
        valid = (density > 0.0) & (density < 1e300) & masked
        weight = where(valid, density, 0.0)
        norm = norm + weight
        mask_count = mask_count + where(masked, 1.0, 0.0)
        return (norm, mask_count), weight

    (norm, mask_count), weights = scan(n, step, (0.0, 0.0), into="channel_weights")
    # if all inverses failed numerically, uniform over the masked channels, so
    # that the weights stay a function of the event alone
    degenerate = norm == 0.0
    safe_norm = where(degenerate, 1.0, norm)
    uniform = 1.0 / where(mask_count > 0.0, mask_count, 1.0)
    return generate(
        n,
        lambda i: where(
            degenerate, where(mask[i] > 0.0, uniform, 0.0), weights[i] / safe_norm
        ),
    )
