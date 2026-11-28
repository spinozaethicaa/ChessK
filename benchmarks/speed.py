import argparse
import json
import platform
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))

import texel
from model_library import ModelLibrary,model_search


POSITIONS=[
    'r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4',
    'r1bq1rk1/pp2bppp/2n1pn2/3p4/2PP4/2N1PN2/PP3PPP/R2QKB1R w KQ - 0 9',
    'r2q1rk1/1b2bppp/p2ppn2/1p6/3NP3/1BN1B3/PPP2PPP/R2Q1RK1 w - - 0 11',
    '2r2rk1/pp1bqppp/2n1pn2/3p4/3P4/2PBPN2/P1Q2PPP/R4RK1 w - - 0 14',
    '8/5pk1/6p1/3P4/5KP1/8/8/8 w - - 0 1',
    '4k3/pp3ppp/8/3r4/3R4/8/PP3PPP/4K3 w - - 0 1',
]


def main():
    parser=argparse.ArgumentParser(description='Measure ChessK search speed under the current interpreter.')
    parser.add_argument('--model',help='Archived model name; default is the current engine.py with default weights')
    parser.add_argument('--depth',type=int,default=4)
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    if args.model:
        model=ModelLibrary().load(args.model)
        model_search(model)
        module=texel.engine_module(model['reference_engine'])
        weights=model['weights']
        label=model['model_name']
    else:
        module=texel.engine_module(None)
        weights=module.DEFAULT_WEIGHTS
        label='engine.py (default weights)'
    best=None
    nodes=0
    for _ in range(args.repeats):
        started=time.perf_counter()
        nodes=0
        for fen in POSITIONS:
            nodes+=module.search(module.Position(fen),time_ms=10**7,max_depth=args.depth,weights=weights)['nodes']
        elapsed=time.perf_counter()-started
        best=elapsed if best is None else min(best,elapsed)
    print(json.dumps(dict(interpreter=f'{sys.implementation.name} {platform.python_version()}',model=label,depth=args.depth,positions=len(POSITIONS),nodes=nodes,best_seconds=round(best,3),nodes_per_second=round(nodes/best)),indent=1))


if __name__=='__main__':
    main()
