"""Stable low-rank observation forecast mixed with the frozen calibrated field."""
import numpy as np

def propagate(history,revealed,rank=6):
    support = revealed if revealed is not None else history
    center = support.mean(0)
    x = (support-center).reshape(len(support),-1)
    # Estimate temporal POD using all snapshots on a fixed spatial subsample.
    small = x[:,::4].astype('d')
    vals,u = np.linalg.eigh(small@small.T)
    if vals[-1]<=1e-14:
        return np.broadcast_to(center,(200,)+center.shape)
    keep=np.flatnonzero(vals>vals[-1]*1e-7)[-rank:]
    coordinates=u[:,keep]*np.sqrt(vals[keep])
    operator=np.linalg.lstsq(coordinates[:-1],coordinates[1:],rcond=1e-6)[0]
    radius=max(abs(np.linalg.eigvals(operator)))
    operator/=max(radius,1)
    modes=(u[:,keep].T@x)/np.sqrt(vals[keep])[:,None]
    state=coordinates[-1]
    path=[]
    for _ in range(200):
        state=state@operator
        path.append(state)
    return (center+(np.stack(path)@modes).reshape(200,*center.shape)).astype('f4')

"""Use only a mature half-window to test the upstream half-window dynamics."""
def proposal(history, revealed, reference):
    if revealed is None:
        return reference
    earlier, later = np.split(revealed, 2)
    check = propagate(history, earlier)[:len(later)]
    predicted = check - check.mean(0)
    observed = later - later.mean(0)
    gain = np.mean(2 * predicted * observed - predicted**2, axis=(0, 2), dtype="d")
    energy = np.mean(observed**2, axis=(0, 2), dtype="d")
    skill = np.divide(gain, energy, out=np.zeros_like(gain), where=energy > 0).clip(0, 1)
    forecast = propagate(history, revealed)
    return reference + skill.astype("f4")[None, :, None] * (forecast - reference)

