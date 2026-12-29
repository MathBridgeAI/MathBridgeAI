"""Controlled error of the solver jobs (mapped to a fixed message in ``worker``)."""


class UnsupportedProblemError(ValueError):
    """The input is valid, but there is no supported (or no known) way to solve it."""
