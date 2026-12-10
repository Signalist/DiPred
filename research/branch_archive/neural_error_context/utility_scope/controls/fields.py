"""Shared physical forecast bank, one native 20-frame issue supplied by the caller."""
from seven_bank import SevenBank

KEYS=('A','X','T','B','G','S','Q')

class Fields:
    def __init__(self):
        self.bank=SevenBank()

    def __call__(self,x,b,v):
        forecasts=self.bank(x,b,v)
        return dict(zip(KEYS,forecasts.unbind(2)))
