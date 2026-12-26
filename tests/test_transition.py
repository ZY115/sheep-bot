from pathlib import Path
import cv2
from player import Player
from guide import stage


class Still:
    gentle=False
    time=0.
    def __init__(self):
        self.img=self.load(1)
    @staticmethod
    def load(n):
        return cv2.imread(str(Path(__file__).parent/"data"/f"level{n}.png"))[:,:,::-1].copy()
    def clock(self):
        return self.time
    def sleep(self,seconds):
        self.time+=seconds
    def capture(self):
        return self.img


def test_two_level_transition_cannot_pollute_previous_game():
    phone=Still()
    p=Player(phone,moves=0,undos=0,shuffles=0,say=lambda *_:None)
    p.begin()
    assert stage(p.canvas)==(1,2) and not p.next_level(phone.img)
    f=p.frame.faces[0]
    p.frame.faces=[f]
    p.world.bar=[f.kind,f.kind]
    known=len(p.eye.album.kinds)
    phone.img=phone.load(2)
    assert stage(phone.img)==(2,2) and p.next_level(phone.img)
    begin=phone.time
    verdict,_,went=p.watch([(f,False)],final=True)
    assert verdict=="换关" and went==[(f,False)] and .4<=phone.time-begin<1.5
    assert len(p.eye.album.kinds)==known


def test_selecting_first_level_status_alone_is_insufficient():
    phone=Still()
    p=Player(phone,moves=0,undos=0,shuffles=0,say=lambda *_:None)
    p.begin()
    phone.img[:270]=phone.load(2)[:270]
    assert stage(phone.img)==(2,2)
    assert not p.next_level(phone.img)

