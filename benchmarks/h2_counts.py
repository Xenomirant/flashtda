"""Benchmark compatibility for the H2 histogram now in the library."""
from functools import partial

from flashtda._histogram import counts as _counts

counts = partial(_counts, dim=2)
