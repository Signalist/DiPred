"""Shared tile input adapter for training, scoring, and cold issue."""

DIRECTION={"history":1,"history_free":1}

def model_inputs(data,ix,arm):
    d=DIRECTION.get(arm,0)
    return (*[data[k][ix,d].float() for k in ("mag","odd","u")],data["unit"][ix])
