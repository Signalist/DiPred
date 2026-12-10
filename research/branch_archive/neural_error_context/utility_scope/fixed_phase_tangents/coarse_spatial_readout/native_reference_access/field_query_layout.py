"""Arithmetic for the shared band-major Haar representation of six velocity fields."""

OBSERVED,LAST,NATIVE,HISTORY,REFERENCE,DISAGREEMENT=range(6)


def physical_bands(query):
    """Read the 48 physical channels as four bands, six fields, two components."""
    assert query.shape[1]==82
    return query[:,:48].unflatten(1,(4,6,2))
