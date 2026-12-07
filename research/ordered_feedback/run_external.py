"""Initialize the pinned Arrow reader before the older CORR checkout adds its homonymous transport module."""
import argparse
import sys

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('stage',choices=['baseline','archive','confirm','fork'])
    args=parser.parse_args()
    # external_data and legacy CORR use different top-level modules called transport.
    # The registered reader is the same one used by external.dataset().
    from .base import Bases
    from predict_prefix import Predictor
    from external_data import read_window
    if args.stage=='baseline':
        from .baseline import run
        run(['cylinder7'])
    elif args.stage=='archive':
        from .archive import main as archive
        archive(['cylinder7'])
    elif args.stage=='confirm':
        from .confirm import main as confirm
        confirm(['cylinder7'])
    else:
        from .fork import run
        run('cylinder7')
if __name__=='__main__':main()
