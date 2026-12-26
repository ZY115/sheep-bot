"""用项目自带的模拟手机核对从像素到点击的闭环。模拟弹窗和触摸都只在内存中运行。"""
import argparse
import csv
import random
import statistics
import sys
from pathlib import Path
from contextlib import nullcontext

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("csv",type=Path)
    parser.add_argument("seeds",type=int,nargs="+")
    parser.add_argument("--random",action="store_true",help="固定图案数量后打乱牌序，测试卡死时能否正确结束")
    parser.add_argument("--items",action="store_true",help="启用模拟器的虚拟道具和弹窗")
    a=parser.parse_args()
    sys.path.insert(0,str(a.root.resolve()))
    import cv2
    cv2.setNumThreads(1)
    import solver
    from fakegame import FakePhone, Look, Shop, daily_shape, deal
    from player import Player, Stop
    if a.items:
        from items import Helper, Text
        def fake_text(img):
            return [Text(q.text,q.x-q.size*len(q.text)/2,q.y-q.size/2,q.size*len(q.text),q.size)
                    for q in phone.words() if q.text]

    with a.csv.open("x",newline="") as file, (solver.Session() if hasattr(solver,"Session") else nullcontext()) as session:
        out=csv.writer(file)
        out.writerow(["seed","total","program","device","steps","clicks","wasted","looks","mae","over30","peak_bar","virtual_seconds"]
                     + (["items"] if a.items else []))
        if session is not None:solver.warm(session)
        else:solver.warm()
        for seed in a.seeds:
            tiles=deal(daily_shape(random.Random(seed)),seed=seed,neat=not a.random)
            phone=FakePhone(tiles,Look(unit=9.4,left=88.,jpeg=88),seed=seed,lag=.12,shop=Shop() if a.items else None)
            quiet=lambda *args:None
            params=dict(on_stuck=Helper(phone,fake_text,quiet)) if a.items else dict(moves=0,shuffles=0,undos=0)
            p=Player(phone,seconds=20,rollouts=240,threads=1,say=quiet,**params)
            if session is not None:p.session=session
            real=p.think
            errors=[]
            def observe(img):
                answer,faces,sit=real(img)
                if not a.items:
                    assert not sit.moves and not sit.shuffles and not sit.undos and not any(sit.out)
                    assert not p.shelf and p.world.total is None and p.on_stuck is None
                    assert not any(option.route_moves > 0 or option.tile < 0 for option in answer.options)
                    assert max(answer.move_out, answer.shuffle, answer.undo) < 0
                errors.append(abs(answer.left-phone.left()))
                if len(errors)>len(tiles)*2:raise RuntimeError("核对次数异常")
                return answer,faces,sit
            p.think=observe
            try:status=p.play(len(tiles)+10)
            except Stop as e:status=type(e).__name__
            if status=="won":assert phone.status=="won" and phone.left()==0 and (a.items or p.steps==len(tiles))
            if not a.items:
                assert not p.used and not phone.sent and not p.revived
                assert p.steps <= len(tiles) and phone.left() == len(tiles)-p.steps
                assert (status == "won") == (phone.status == "won")
            row=[seed,len(tiles),status,phone.status,p.steps,phone.clicks,phone.wasted,len(errors),
                 round(statistics.mean(errors),3) if errors else None,sum(x>=30 for x in errors),
                 phone.crowd,round(phone.clock(),3)]
            if a.items:row.append(" ".join(p.used) or "-")
            print(*row,flush=True)
            out.writerow(row)
            file.flush()
if __name__=="__main__":main()
