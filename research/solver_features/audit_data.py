"""Run the inherited physical trajectory inventory in this experiment's output directory."""
from research.update_mechanism import provenance
from .core import OUT,CFG
if __name__=="__main__":
    provenance.OUT=OUT
    provenance.CFG=CFG
    provenance.run()
