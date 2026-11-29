"""Reuse the earlier Native releases with artifacts isolated to this study."""
from research.corrector_cross_window_spacetime import data as previous_loader

from .protocol import CACHE, OUT


def study(raw):
    # The earlier loader stores run-local manifests in these module paths.
    previous_loader.OUT, previous_loader.CACHE = OUT, CACHE
    return previous_loader.Study(raw)


assemble = previous_loader.assemble
