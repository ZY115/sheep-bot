"""Confirm time partition invariance including a missed click and two overlapping fades."""
import random
from device import Timeline

class Phone(Timeline):
    def _background(self):
        return None

def run(rng,drop):
    cards=[(j*8,0,1,j//3) for j in range(6)]
    phone=Phone(cards,seed=2718,lag=.3,fly=.42,vanish=.46)
    phone.drop_clicks=drop
    out=[]
    def advance(target):
        if rng is not None:
            for k in range(rng.randrange(55)):
                phone.sleep((target-phone.now)*rng.random())
        phone.sleep(max(0,target-phone.now))
    for j,card in enumerate(phone.tiles):
        advance(j*.111)
        x,y=phone._place(j)
        phone.click(x+4*phone.look.unit,y+4*phone.look.unit)
    for at in (.74,.9,1.024,1.21,1.401,1.403,1.57,1.734,1.736,2.):
        advance(at)
        out.append((phone.status,phone.left(),phone.wasted,tuple(phone.bar),
                    tuple(card['where'] for card in phone.tiles),len(phone.moving),len(phone.fading)))
    return out

if __name__=='__main__':
    r=random.Random(27)
    for drop in (0.,.2,.5,1.):
        ref=run(None,drop)
        if not drop:
            assert len(ref[4][3])==6 and len(ref[5][3])==3
            assert ref[7][0]=='playing' and ref[8][0]=='won'
        for _ in range(250):assert run(r,drop)==ref
    print('1000 partitions matched, including dropped touches')
