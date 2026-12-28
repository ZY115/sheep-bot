"""Two reproducible Windows demonstrations of the preselected public policy.

The decision process has only the normal stdin view protocol. The parent
process renders or simulates the anonymized development board and checks
the accepted sequence. Neither outcome table enters a decision.
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import random
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE))
from prefix import Replay, solver, load_start
from blind_demo import Direct, change_hidden
from diagnose import check_path
from run import sha, rows

DATA = HERE/'results'
LOCK = '6d7a0c8052d4855be33c502fbfa6b0370be0052a3f70e4766a6097c30f1b9323'
EXE = ROOT/'out/study/route82/observe.exe'
CONDITIONS = {
    'normal': (0, 30.8, .30, .42, .46, 0.),
    'miss': (0, 30.8, .30, .42, .46, .03),
    'shift': (21, 27.4, .24, .38, .38, .03),
    'late': (96, 30.8, .36, .52, .59, .03),
}


def checked():
    plan = DATA/'195-selection/lock.json'
    assert sha(plan) == LOCK
    frozen = json.loads(plan.read_bytes())
    policy = frozen['primary']
    info = json.loads((DATA/'196-design/noise-design.json').read_bytes())
    assert info['selection'] == LOCK and info['primary'] == policy
    assert sha(EXE) == info['exe'] == '79d58650334ba88584083f848aba8afdf578d3118a3fabf7f72b49e4737aa444'
    params = {k: str(v) for k,v in frozen['settings'][policy].items() if k.startswith('STUDY_')}
    assert info['params'] == params
    for k, h in frozen['models'].items():
        path = (ROOT/k).resolve()
        assert path.is_relative_to(ROOT) and sha(path) == h
    assert set(k for k in params.values() if k.endswith('.bin')) == {
        k for k in frozen['models'] if k.startswith('out/')}
    return policy, params


def geometry(policy, params, offset, challenge=False):
    start = load_start('corrected')
    if offset == 0:
        start = solver.Situation([], [], start.kinds, [0]*start.kinds, [0]*start.kinds, hidden=-1)
    game = Replay(start, .4)
    rng = random.Random(324811)
    rng.shuffle(game.left)
    visible = start if offset else game.observe()
    actions = []
    contrasts = 0
    requests = 0
    with Direct(EXE, params) as child:
        while game.left:
            assert visible.hidden == -1 and len(visible.past) == offset + len(actions)
            if challenge and not offset:
                visible, n = change_hidden(game,visible,rng)
                contrasts += int(n>0)
            answer = solver.decide(visible, seconds=0, threads=1, rollouts=240,
                                   most=12, seed=1+len(visible.past), session=child)
            requests += 1
            if not answer.line:
                assert len(visible.bar) == 6
                assert all(not x.lit or visible.bar.count(x.kind)<2 for x in visible.tiles)
                break
            game.mind = list(answer.mind)
            tiles = visible.tiles
            mark = len(actions)
            for index in answer.line:
                t = tiles[index]
                now = next((p for p in visible.tiles if p.lit and
                            (p.x,p.y,p.kind) == (t.x,t.y,t.kind)), None)
                if now is None:break
                actions.append(game.take(now))
                visible = game.observe()
            assert mark < len(actions)
    if challenge and not offset:assert contrasts > 0
    deck = json.loads((HERE.parent/'blind/round234.json').read_text(encoding='utf8'))['cards']
    positions = {c[0]: i for i,c in enumerate(deck)}
    won = int(not game.left and not game.bar)
    check_path([(x,y,-z,t) for _,x,y,t,z in deck],
               list(range(offset)) + [positions[x] for x in actions], won)
    expected = next(r for r in rows(DATA/'211-example/rep82k.csv')
                    if r['arm']==policy and int(r['offset'])==offset)
    steps = offset+len(actions)
    assert all(str(v)==expected[k] for k,v in dict(
        win=won,steps=steps,requests=requests,searches=child.search,
        path=hashlib.sha256(json.dumps(actions).encode()).hexdigest()).items())
    label = '原版' if policy=='stock' else '候选'
    print(f'{label}  从第 {offset} 步开始  共完成 {steps}/234  决策 {requests} 次  '
          + ('已清空' if won else f'余 {234-steps} 张'),flush=True)


def pictures(policy, params, condition, mode):
    import sampling
    import calibration
    seed,left,lag,fly,vanish,drop = CONDITIONS[condition]
    assert sampling.pixels.settings(policy,False) == params
    sampling.pixels.cv2.setNumThreads(1)
    sampling.pixels.windows_fonts()
    print(f'运行内存模拟  {condition}  取图模式 {mode}', flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp)
        a = argparse.Namespace(exe=EXE, out=dest, policy=policy, mode=mode, seed=seed,
                               left=left, lag=lag, fly=fly, vanish=vanish, drop=drop,
                               hasty=0., deaf=0., area=1, trace=False, archived=False,
                               verbose=False, weighted=False, only_missing=False, recognized=False)
        with contextlib.redirect_stdout(io.StringIO()):
            (calibration.simulate if mode==15 else sampling.simulate)(a)
        result = json.loads((dest/(policy+'.json')).read_bytes())
    if mode==15:
        f, label = '183-calibration', 'tempo82'
    else:
        f, label = '180-reading', 'sam82'
    key = f'{label}{condition}m{mode}/{policy}'
    ref = next(r for r in rows(DATA/f/'checked.csv') if r['name']==key)
    for k in ('result','device','accepted','steps','bar','remaining','clicks','misses',
              'frames','requests','searches','path','synchronized'):
        if str(result[k]) != ref[k]:
            raise ValueError(f'{k} changed on this build or font version')
    print(f"已接受 {result['accepted']} 张  漏点 {result['misses']} 次  "
          f"读取 {result['frames']} 帧  余 {result['remaining']} 张",flush=True)


def main():
    if sys.platform!='win32' or not __debug__:
        raise RuntimeError('Use a Windows build of Python with assertions enabled')
    cli=argparse.ArgumentParser()
    cli.add_argument('--images', choices=CONDITIONS)
    cli.add_argument('--mode',type=int, choices=(0,3,15))
    cli.add_argument('--challenge',action='store_true')
    args=cli.parse_args()
    if args.mode is not None and not args.images:cli.error('--mode requires --images')
    if args.images and args.challenge:cli.error('--challenge applies to geometry only')
    os.chdir(ROOT)
    policy,params=checked()
    if args.images:
        pictures(policy,params,args.images,args.mode or 0)
    else:
        for offset in (0,156):
            geometry('stock',{},offset,args.challenge)
            geometry(policy,params,offset,args.challenge)
    print('逐局结果和操作顺序摘要均已核对。仅为同一副重建牌的离线回放。')


if __name__=='__main__':
    main()
