"""Stable batch adapter for the source-frozen ordinary direct baseline."""
import sys
from pathlib import Path
location=Path(__file__).resolve().parent
if str(location) not in sys.path:sys.path.insert(0,str(location))
from issue_shadow import ShadowIssue
from no_support import without_support
import torch

class PlainComparator(ShadowIssue):
    def __init__(self):
        super().__init__('no_update_42_900','strong')
    @torch.inference_mode()
    def from_history(self,x,b,history):
        """Optional shared-cache entry; history must be the exact released FixedHistory(42) field."""
        return without_support(self.net,x,b,history)
