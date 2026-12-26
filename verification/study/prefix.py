"""Replay captured public prefixes via the actual C++ decision protocol on Windows."""
import json
import subprocess
import sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'verification/blind')]
import solver
from continue_round import run,load_start,Replay


class Pipe:
    def __init__(self,exe,model):
        self.child=subprocess.Popen([str(exe),str(model),'--session'],
                                    stdin=subprocess.PIPE,stdout=subprocess.PIPE)
    def __enter__(self):
        return self
    def __exit__(self,*args):
        self.child.stdin.close()
        self.child.stdout.close()
        if self.child.wait(timeout=10)!=0 and not args[0]:
            raise RuntimeError('decide terminated')
    def request(self,text,timeout):
        data=text.encode()
        self.child.stdin.write(f'{len(data)}\n'.encode()+data)
        self.child.stdin.flush()
        parts=[]
        while line:=self.child.stdout.readline():
            if line.strip()==b'end':
                return b''.join(parts).decode()
            parts.append(line)
        raise RuntimeError(f'decide terminated mid-frame: {self.child.poll()}')


def focus(session):
    v=load_start('corrected')
    game=Replay(v)
    for step in [157,161]:
        if step==161:
            for target in [167,175,165,166]:
                card=next(c for c in game.left if c[0]==target)
                choice=next(t for t in v.tiles if t.lit and [t.x,t.y,t.kind]==card[1:4])
                assert game.take(choice)==target
                v=game.observe()
        ans=solver.decide(v,seconds=0,threads=1,rollouts=240,seed=step,most=12,session=session)
        line=[v.tiles[i] for i in ans.line]
        print(step,'bar',v.bar,'line',[(t.x,t.y,t.kind,t.pile) for t in line],flush=True)
        assert all(t.lit for t in line)
        game.mind=list(ans.mind)


def test(exe,model,repeat,jobs,most=12):
    def worker(i):
        with Pipe(exe,model) as pipe:
            return run(pipe,240,1+104729*i,most=most)
    with Pipe(exe,model) as pipe:
        focus(pipe)
    with ThreadPoolExecutor(jobs) as pool:
        yield from pool.map(worker,range(repeat))


if __name__=='__main__':
    import argparse
    cli=argparse.ArgumentParser()
    cli.add_argument('exe',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--model',type=Path,default=Path('solver/net.bin'))
    cli.add_argument('--repeat',type=int,default=24)
    cli.add_argument('--jobs',type=int,default=8)
    cli.add_argument('--most',type=int,default=12)
    a=cli.parse_args()
    with a.out.open('x') as f:
        wins=0
        for row in test(a.exe,a.model,a.repeat,a.jobs,a.most):
            print(json.dumps(row),file=f,flush=True)
            wins+=row['won']
    print(wins,'/',a.repeat)
