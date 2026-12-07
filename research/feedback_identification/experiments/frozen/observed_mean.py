"""Channelwise combination with the latest empirical observation mean."""
def proposal(history, revealed, reference):
    support = history if revealed is None else revealed
    return support.mean(0, keepdims=True)

