"""Issue 20 or 200 physical frames using only the initial 20-frame history."""
import argparse
import torch
from research.structured_residual.core import Native
from research.residual_mechanism.predict import predict as issue
from .score import network
from .train import DEVICE,setup


def main():
    p=argparse.ArgumentParser()
    p.add_argument("input");p.add_argument("output")
    p.add_argument("--horizon",type=int,choices=[20,200],default=20)
    p.add_argument("--open",action="store_true")
    p.add_argument("--seed",type=int,choices=[42,7,109],default=42)
    p.add_argument("--protocol",choices=["cross","same"],default="cross")
    args=p.parse_args()
    setup()
    h=torch.load(args.input,map_location=DEVICE)
    net=network(args.protocol,args.seed,"Response-physical")
    issued=issue(h,Native(device=DEVICE),net,args.horizon,20,not args.open)
    torch.save(issued.cpu(),args.output)


if __name__=="__main__":
    main()
