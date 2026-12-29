"""No device, no real window, no inference."""
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import numpy as np
import pytest

import play
import window_stream as ws


def fake_phone():
    img = np.zeros((40,30,3),np.uint8)
    img[:20] = 190
    phone = object.__new__(play.Phone)
    phone.win = NS(id=13,pid=12,x=10,y=30,w=15,h=20)
    phone.fast, phone.frame_shape = True, img.shape
    phone._quick = Mock(return_value=img)
    phone.stream = Mock(age_ms=5., read=Mock(return_value=img.copy()))
    return phone


def test_alignment_and_fallback(monkeypatch):
    monkeypatch.delenv("SHEEP_CAPTURE", raising=False)
    phone = fake_phone()
    ref = phone.capture()
    assert ws.aligned(ref, ref)
    assert not ws.aligned(ref[1:], ref)
    assert not ws.aligned(ref[::-1], ref)
    assert not ws.aligned(ref*0, ref*0)
    phone.stop_stream()
    with patch("window_stream.WindowStream") as feed:
        feed.return_value.read.return_value = ref[::-1]
        phone.start_stream()
        feed.return_value.close.assert_called_once()
        assert phone.stream is None and phone.animation_frame() is ref


def test_freshness_and_one_close():
    api = Mock()
    ages = iter([2.,85.,5.,-1.])
    def read(handle, ptr, size, wait, limit, age, token):
        token._obj.value = api.sheep_read.call_count
        age._obj.value = next(ages)
        return 1
    api.sheep_read.side_effect = read
    with patch("window_stream.prepare",return_value=api):
        feed = ws.WindowStream(NS(id=2,pid=1),(4,3,3))
    assert feed.read() is not None
    assert feed.read() is None
    assert feed.read() is not None and api.sheep_read.call_args.args[3] == 0
    assert feed.read() is None
    feed.close()
    feed.close()
    assert feed.read() is None
    api.sheep_close.assert_called_once()


@pytest.mark.parametrize("bad", [None,OSError(),np.ones((3,3,3))])
def test_independent_verification_and_missing_frames(bad):
    p = fake_phone()
    stream = p.stream
    image = p.capture()
    stream.read.assert_not_called()
    stream.discard.assert_called_once()
    assert p.animation_frame() is not image and p.last_capture == "stream" and p.frame_age_ms == 5.
    stream.read.side_effect = [bad]
    assert p.animation_frame() is image and p.last_capture == "quartz" and p.frame_age_ms is None
    assert (p.stream is None) == (bad is not None)


def test_click_barrier():
    phone = fake_phone()
    phone.q,phone.m,phone._ready,phone._mouse = Mock(),Mock(),Mock(),Mock()
    phone.gentle = False
    phone.animation_frame()
    phone.click(10,10)
    phone.m.post_click.assert_called_once_with(15.,35.,.04,.02)
    phone.stream.discard.assert_called_once()


@pytest.mark.parametrize("failure",[None,KeyboardInterrupt(),play.Stop("stop")])
def test_cleanup_on_exit(failure):
    p = fake_phone()
    p.m,p.start_stream = Mock(),Mock()
    stream = p.stream
    args = NS(no_panel=True,field_rescue=True)
    with patch("play.connect",return_value=p), patch("play.Reader"), patch("play.solver.ready",return_value=True), \
         patch("play.solver.warm"), patch("play.Panel"), patch("play.run",side_effect=failure):
        if failure:
            with pytest.raises(type(failure)):
                play.play_session(args,None)
        else:
            play.play_session(args,None)
    stream.close.assert_called_once()
    assert p.stream is None



def test_transition_uses_video_but_initial_board_uses_independent_capture():
    from test_transition import Still
    from player import Player
    class Video(Still):
        reads = 0
        def animation_frame(self):
            self.reads += 1
            return self.load(2)
    phone = Video()
    p = Player(phone, moves=0, undos=0, shuffles=0, say=lambda *_:None)
    p.require_board = True
    p.begin()
    assert phone.reads == 0
    f = p.frame.faces[0]
    p.frame.faces = [f]
    p.world.bar = [f.kind,f.kind]
    count = len(p.eye.album.kinds)
    verdict, _, _ = p.watch([(f,False)], final=True)
    assert verdict == "换关" and phone.reads >= 2
    assert len(p.eye.album.kinds) == count


def test_disabled_source_never_starts(monkeypatch):
    monkeypatch.setenv("SHEEP_CAPTURE","quartz")
    p = fake_phone()
    p.stop_stream()
    with patch("window_stream.WindowStream") as feed:
        p.start_stream()
        feed.assert_not_called()

@pytest.fixture
def tiles():
    from test_transition import Still
    from player import Player
    fake = Still()
    fake.img = fake.load(2)
    p = Player(fake, moves=0, undos=0, shuffles=0, say=lambda *_:None)
    p.require_board = True
    p.begin()
    ph = p.phone = fake_phone()
    ph.frame_shape = fake.img.shape
    ph.stream.read.return_value = fake.img.copy()
    ph.stream.token = 7
    ph.stream.current.return_value = True
    ph._quick.return_value = fake.img
    ph.gentle = False
    ph.q,ph.m,ph._ready,ph._mouse = Mock(),Mock(),Mock(),Mock()
    p.slot_guard = object()
    p.recalled = False  # 已确认过一次落槽
    p.tapped = ph.clock()-1.
    try:
        yield p, p.frame.faces[0], ph
    finally:
        if p.reader is not None:
            p.reader.shutdown()


def test_video_press_with_precomputed_vision(tiles):
    p, f, phone = tiles
    version = p.eye.album.version
    p.prefetch()
    assert p.preview_job.result(timeout=2).faces
    assert p.eye.album.version == version
    with patch.object(p.eye, "look", side_effect=AssertionError("duplicate check")):
        assert p.press([(f,False)],p.canvas) == [(f,False)]
    phone._quick.assert_not_called()
    phone.stream.read.assert_called_once()
    phone.m.post_click.assert_called_once()
    phone.stream.discard.assert_called_once()
    assert p.preview is None


@pytest.mark.parametrize("risk", ["five","six","pile","loose","retry","clearing","uncertain","gentle","end","recalled"])
def test_risky_tile_always_independent(tiles,risk):
    p,f,ph = tiles
    if risk in ("five","six"): p.world.bar = list(range(5 if risk=="five" else 6))
    if risk=="pile": p.pile_cells = {p.eye.cell(f)}
    if risk=="retry": p.video_retry_at = p.steps+1
    if risk=="clearing": p.clearing = [(3,ph.clock())]
    if risk=="uncertain": f.sure = False
    if risk=="gentle": ph.gentle = True
    if risk=="end": p.frame.faces = p.frame.faces[:3]
    if risk=="recalled": p.recalled = True
    assert p.read_tile(f,risk=="loose")[2] is None
    ph.stream.read.assert_not_called()
    ph._quick.assert_called_once()


@pytest.mark.parametrize("change",["step","template","board","newer","worker_error"])
def test_preview_invalidated(tiles,change):
    p,f,ph=tiles
    p.prefetch()
    p.preview_job.result(timeout=2)
    if change=="step": p.steps += 1
    if change=="template": p.eye.album.version += 1
    if change=="board":
        from copy import copy
        p.frame = copy(p.frame)
    if change=="newer": ph.stream.current.return_value=False
    if change=="worker_error": p.preview[-1].result = Mock(side_effect=RuntimeError("vision"))
    ph.stream.read.return_value=None
    assert p.read_tile(f, False)[2] is None
    ph._quick.assert_called_once()
    ph.m.post_click.assert_not_called()


def test_changed_tile_never_sent(tiles):
    p,f,ph = tiles
    ph.stream.read.return_value[p.inside(f)] = 0
    assert not p.press([(f,False)],p.canvas)
    ph.m.post_click.assert_not_called()
    assert p.video_retry_at > p.steps


def test_notification_expires_before_dispatch(tiles):
    from player import ExpiredClick
    p,f,ph = tiles
    _,_,sample=p.read_tile(f, False)
    assert sample is not None
    ph._ready.side_effect = lambda *a: setattr(ph.stream.current,"return_value",False)
    with pytest.raises(ExpiredClick):
        ph.video_click(*f.center,sample)
    ph.m.post_click.assert_not_called()


def test_stream_tokens_are_unique():
    api=Mock()
    def read(handle, ptr, size, wait, limit, age, token):
        token._obj.value=13
        age._obj.value=5.
        return 1
    api.sheep_read.side_effect=read
    with patch("window_stream.prepare",return_value=api):
        feed=ws.WindowStream(NS(id=2,pid=1),(2,2,3))
    assert feed.read(verify=True) is not None
    assert feed.read(verify=True) is None
    feed.close()
    assert not feed.current(13)



def test_expired_before_down_rolls_back_pending_not_an_actual_miss(tiles):
    p,f,ph=tiles
    p.world.bar=[f.kind,f.kind]
    p.last_landing="old"
    p.tape=Mock()
    ph._ready.side_effect=lambda *a: setattr(ph.stream.current,"return_value",False)
    assert p.press([(f,False)],p.canvas)==[]
    assert p.world.bar==[f.kind,f.kind] and p.last_landing=="old"
    assert not (p.pending or p.looks or p.taken or p.clearing or p.dirty or p.slots.hits or p.marks)
    assert not p.missed_single and p.video_retry_at>p.steps
    assert not [c for c in p.tape.tell.call_args_list if 'click' in c.kwargs]
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize("dy,kind,reject", [(32,0,True),(10,0,True),(32,1,False),(86,0,True)])
def test_moving_tile_is_not_a_new_reveal(tiles,dy,kind,reject):
    from vision import Face, Frame
    p,_,phone=tiles
    # 实机自制关第 86 步，玉米下移三格后曾有连续两帧静止。
    old=Face(375,559,79,81,0)
    new=Face(375,559+dy,79,81,kind)
    p.frame=Frame([old],[])
    p.pending=[(old,False)]
    p.taken=[old]
    p.eye.look=Mock(return_value=Frame([new],[]))
    p.opened=Mock(return_value=[])
    assert (p.uncovered() is None) == reject
    if reject:
        adjacent=Face(418,698,79,81,0)
        p.frame.faces.append(adjacent)
        p.eye.look.return_value=Frame([adjacent],[])
        assert p.uncovered() is not None
    phone.m.post_click.assert_not_called()


@pytest.mark.parametrize("shift",[-1,0,1])
def test_lower_pile_accepts_shifted_edges_only_with_complete_evidence(shift):
    from vision import Eye
    def count(a):
        v=a.mean(axis=2)
        return Eye.lower_edges(a,v.mean(axis=1),v.std(axis=1))
    strip=np.full((112,32,3),(194,248,118),np.float32)
    strip[:57]=(69,96,12)
    for i in range(8,57,8):
        strip[i+shift]=(31,47,3)
    assert count(strip)==7
    broken=strip.copy()
    broken[24+shift]=(69,96,12)
    assert count(broken)==0
    broken=strip.copy()
    broken[57:]=(69,96,12)
    assert count(broken)==0
    assert count(strip[:,:,::-1])==0
    strip[10:14,:12]=190
    assert count(strip)==0


def test_last_lower_edge_needs_outline_and_grass():
    from vision import Eye
    def count(a):
        v=a.mean(axis=2)
        return Eye.lower_edges(a,v.mean(axis=1),v.std(axis=1))
    strip=np.full((112,32,3),(195,253,137),np.float32)
    assert count(strip)==0
    strip[:8]=(69,96,12)
    assert count(strip)==0
    strip[8]=(33,48,9)
    assert count(strip)==1
    strip[9:]=235
    assert count(strip)==0


def test_ordinary_tile_timing_never_leaks_to_buttons(tiles):
    p,f,ph = tiles
    ph.capture()
    with patch('play.time.sleep'):
        ph.tile_click(*f.center, None)
        assert ph.m.post_click.call_args.args[2:] == (.034,.009)
        ph.guarded_click(*f.center)
        assert ph.m.post_click.call_args.args[2:] == (.04,.02)
        ph._ready.side_effect=play.Stop('focus')
        with pytest.raises(play.Stop):
            ph.tile_click(*f.center,None)
        assert not ph._tile_only
        assert ph.m.post_click.call_count == 2


def test_tray_filter_does_not_confirm_or_change_board(tiles):
    p,f,ph=tiles
    assert p.local_checks()
    old=p.frame
    v=p.eye.album.version
    assert p.tray_sample(p.canvas)==[]
    assert p.frame is old and p.eye.album.version==v
    assert not p.world.bar and p.steps==0
    ph.m.post_click.assert_not_called()
    ph.stream=None
    assert not p.local_checks()


def test_verify_limit_stays_strict_when_animation_can_wait_longer():
    api=Mock()
    api.sheep_read.return_value=0
    with patch("window_stream.prepare",return_value=api):
        feed=ws.WindowStream(NS(id=2,pid=1),(2,2,3))
    feed.read(wait_ms=4)
    assert api.sheep_read.call_args.args[3:5]==(25,42)
    feed.read(verify=True,wait_ms=9)
    assert api.sheep_read.call_args.args[3:5]==(9,22)
    feed.close()

def test_practice_66_stump_in_flight_aligned_with_grid(tiles):
    from vision import Face, Frame
    p,_,phone=tiles
    stump=Face(332.53,943.41,79,81,2)
    flight=Face(375.28,1028.91,79,81,2)
    p.frame=Frame([stump],[])
    p.pending=[(stump,False)]
    p.taken=[stump]
    p.eye.look=Mock(return_value=Frame([flight],[]))
    p.opened=Mock(return_value=[])
    assert p.uncovered() is None
    phone.m.post_click.assert_not_called()


def test_opening_right_edge_needs_intact_outline():
    from vision import Eye, Face, CUTS
    eye=Eye()
    eye.cut=CUTS[0]
    face=Face(0,0,79,81,0,fit=3.3)
    a=np.full((81,79,3),245,np.uint8)
    a[62:68,-6:-3]=0
    assert eye.clean(a,face)
    for area in [np.s_[61:69,-6:], np.s_[40:59,-5:-3], np.s_[30:33,-5:-3],
                 np.s_[30:40,:5], np.s_[-4:,:]]:
        b=a.copy()
        b[area]=0
        assert not eye.clean(b,face)
    face.whole=False
    assert not eye.clean(a,face)


def test_tray_geometry_only_reused_within_one_image(tiles):
    p,_,ph=tiles
    expected=p.glance(p.canvas)
    with patch.object(p.eye,"tray_faces",wraps=p.eye.tray_faces) as scan:
        row=p.tray_only(p.canvas)
        assert p.glance(p.canvas,tray=row)==expected
        assert scan.call_count==1
        p.glance(p.canvas.copy())
        assert scan.call_count==2
    ph.m.post_click.assert_not_called()


def test_custom_flight_only_for_independent_tiles(tiles):
    import sys
    if sys.platform!='darwin':
        pytest.skip('Mac practice player')
    from historical_taps import PracticePlayer
    from firstlook_kit.guard import SlotGuard
    import solver
    from vision import Face, Frame
    p,_,phone=tiles
    p.__class__=PracticePlayer
    p.slot_guard=SlotGuard()
    faces=[Face(20+100*i,300,79,81,k,fit=3.3) for i,k in enumerate([0,0,0,1,2,3])]
    p.frame=Frame(faces,[])
    p.eye.cell=lambda f:(faces.index(f)*10,0)
    s=solver.Situation([solver.Tile(10*i,0,1000,f.kind) for i,f in enumerate(faces)],[],8)
    a=solver.Answer([solver.Option(i,0,0,0) for i in range(len(faces))],[0])
    p.world.bar=s.bar
    def pick():
        return p.guarded_line(a,faces,s)[0]
    assert pick()==[(o,False) for o in faces[:3]]
    assert not s.bar and all(t.lit for t in s.tiles)
    faces[1].sure=False
    assert len(pick())==1
    faces[1].sure=True
    s.tiles[2].pile=3
    assert len(pick())==3
    s.tiles[1].pile=2
    assert len(pick())==1
    s.tiles[1].pile=0
    s.tiles[0].pile=2
    assert len(pick())==3
    s.tiles[0].pile=0
    s.tiles[1].pile=s.tiles[2].pile=0
    p.clearing=[(0,phone.clock())]
    assert len(pick())==1
    p.clearing=[]
    p.settled=False
    s.bar=p.world.bar=[1,1,2,3]
    assert len(pick())==1
    p.settled=True
    assert len(pick())==3
    s.bar=p.world.bar=[1,1,2,2,3]
    assert len(pick())==1
    s.bar=p.world.bar=[0,1,2,2,3]
    assert len(pick())==2
    a.options[0].route_moves=8
    assert len(pick())==1
    a.options[0].route_moves=-1
    s.bar=p.world.bar=[0,2,3]
    assert len(pick())==2
    p.short_taps=False
    assert len(pick())==1
    phone.m.post_click.assert_not_called()

def test_practice_rejects_off_grid_patch(tiles,monkeypatch):
    import sys
    if sys.platform != 'darwin':
        pytest.skip('Mac practice player')
    from historical_taps import PracticePlayer
    from player import Player, Stop
    from vision import Frame
    p, f, phone = tiles
    p.__class__ = PracticePlayer
    p.frame = Frame([], [], [f])
    monkeypatch.setattr(Player,'uncovered',lambda self:self.frame)
    assert p.uncovered() is None
    with pytest.raises(Stop,match="网格外"):
        p.think(p.canvas)
    p.frame = Frame([f], [])
    assert p.uncovered() is p.frame
    phone.m.post_click.assert_not_called()

def test_practice_tail_video_gate(tiles):
    import sys
    if sys.platform != 'darwin':
        pytest.skip('Mac practice player')
    from historical_taps import PracticePlayer
    p,f,phone = tiles
    p.__class__ = PracticePlayer
    p.pending = [(f,False)]
    p.pile_cells = set()
    assert p.video_ready()
    p.pile_cells.add(p.eye.cell(f))
    assert not p.video_ready()
    p.pile_cells.clear()
    p.world.bar = [2,3,4]
    assert not p.video_ready()
    p.world.bar = []
    p.clearing = [(1,phone.clock())]
    assert not p.video_ready()
    phone.m.post_click.assert_not_called()

def test_practice_release_requires_visible_shift(tiles):
    import sys
    if sys.platform != 'darwin':
        pytest.skip('Mac practice player')
    from historical_taps import PracticePlayer
    from vision import Face,Frame
    p,f,phone = tiles
    p.__class__ = PracticePlayer
    img = np.full((200,360,3), (135,80,24), np.uint8)
    p.eye.rail=(120,40)
    p.learn_tray(img)
    p.settled=False
    p.frame = Frame([f],[])
    p.clearing=[(2,1.),(3,1.75)]
    p.slots.rows=[(1.5,[(44,2),(84,2)])]
    now=Frame([f],[Face(x,125,32,40,3) for x in (44,84)])
    assert p.shifted_triple(now,img)
    now.bar[1].kind=2
    assert not p.shifted_triple(now,img)
    now.bar[1].kind=3
    now.bar[1].x+=40
    assert not p.shifted_triple(now,img)
    now.bar[1].x-=40
    img[140:150,220:230]=255
    assert not p.shifted_triple(now,img)
    img[140:150,220:230]=(135,80,24)
    p.slots.rows.clear()
    assert not p.shifted_triple(now,img)
    phone.m.post_click.assert_not_called()

def test_practice_delayed_reveal_only_after_reconciliation(tiles):
    import sys
    if sys.platform != 'darwin':
        pytest.skip('Mac practice player')
    from historical_taps import PracticePlayer
    from vision import Face,Frame
    from types import SimpleNamespace
    p,f,phone = tiles
    p.__class__ = PracticePlayer
    visible,late,last,prior = [Face(x,300,79,81,k) for x,k in [(0,1),(100,2),(200,3),(150,4)]]
    p.frame = Frame([visible],[])
    p.world.bar = [3]
    p.eye.grid = SimpleNamespace(unit=10,pixel=lambda x,y:(10*x,300))
    p.eye.cell = lambda o:(o.x//10,0)
    p.taken = [last]
    now = Frame([visible,late],[last])
    assert p.delayed_cell(now) is None
    p.previous_batch = (prior,)
    assert p.delayed_cell(now)==(10,0)
    p.pending = [(last,False)]
    assert p.delayed_cell(now) is None
    p.pending = []
    late.kind = last.kind
    assert p.delayed_cell(now) is None
    late.kind = 2
    now.bar = []
    assert p.delayed_cell(now) is None
    phone.m.post_click.assert_not_called()

def test_practice_long_chain(tiles):
    import sys
    if sys.platform!='darwin':
        pytest.skip('Mac practice player')
    from historical_taps import FlightPlayer
    from firstlook_kit.guard import SlotGuard
    import solver
    from vision import Face, Frame
    p,_,phone=tiles
    p.__class__=FlightPlayer
    p.slot_guard=SlotGuard()
    faces=[Face(20+100*i,300,79,81,k,fit=3.3) for i,k in enumerate([0,0,0,1,1,1,2,3])]
    p.frame=Frame(faces,[])
    p.eye.cell=lambda f:(faces.index(f)*10,0)
    s=solver.Situation([solver.Tile(10*i,0,1000,f.kind) for i,f in enumerate(faces)],[],8)
    a=solver.Answer([solver.Option(i,0,0,0) for i in range(len(faces))],[0])
    p.world.bar=s.bar
    def pick():
        return p.guarded_line(a,faces,s)[0]
    for p.flight_limit in (4,5,6):
        assert pick()==[(o,False) for o in faces[:p.flight_limit]]
    assert not s.bar and all(t.lit for t in s.tiles)
    faces[5].y=520
    assert pick()[0][0] is faces[5]
    faces[5].y=300
    faces[5].sure=False
    assert len(pick())==3
    faces[5].sure=True
    s.bar=p.world.bar=[2,3]
    assert len(pick())==4
    p.settled=False
    assert len(pick())==3
    p.settled=True
    a.options[0].route_moves=8
    assert len(pick())==1
    phone.m.post_click.assert_not_called()


def test_practice_caption_is_not_a_board_bypass(tiles):
    import sys
    if sys.platform!='darwin':
        pytest.skip('Mac practice player')
    from historical_taps import FlightPlayer
    p,_,phone=tiles
    p.__class__=FlightPlayer
    p.trace=None
    p.world.bar=[]
    p.eye.rail=(p.canvas.shape[0]*.81,p.canvas.shape[1]/8)
    p.frame.faces=p.frame.faces[:1]
    y,pitch=p.eye.rail
    frame=p.canvas.copy()
    frame[int(y-.4*pitch):]=[255,235,30]
    frame[int(y+.45*pitch):int(y+.74*pitch)]=0
    assert p.clear_caption(frame)
    assert p.covered_up(frame)
    p.checking_tile=True
    assert not p.covered_up(frame)
    frame[:int(y-.7*pitch)]=0
    assert p.covered_up(frame)
    phone.m.post_click.assert_not_called()


def test_practice_identical_six(tiles):
    import sys
    if sys.platform!='darwin':
        pytest.skip('Mac practice player')
    from historical_taps import GrassPlayer
    from firstlook_kit.guard import SlotGuard
    import solver
    from vision import Face, Frame
    p,_,phone=tiles
    p.__class__=GrassPlayer
    p.slot_guard=SlotGuard()
    faces=[Face(20+100*i,300,79,81,k,fit=3.3) for i,k in enumerate([0,0,0,0,0,0,2,3])]
    p.frame=Frame(faces,[])
    p.eye.cell=lambda f:(faces.index(f)*10,0)
    s=solver.Situation([solver.Tile(10*i,0,1000,f.kind) for i,f in enumerate(faces)],[],8)
    a=solver.Answer([solver.Option(i,0,0,0) for i in range(len(faces))],[0])
    p.world.bar=s.bar
    def pick():
        return p.guarded_line(a,faces,s)[0]
    p.flight_limit=6
    line=pick()
    assert len(line)==6 and p.burst(line,False)==6
    assert p.burst(line,True)<=3
    p.clearing=[(0,phone.clock())]
    assert p.burst(line,False)==1
    p.clearing=[]
    s.bar=p.world.bar=[0]
    assert len(pick())==5
    faces[4].sure=False
    assert len(pick())<=3
    phone.m.post_click.assert_not_called()


def test_recovery_requires_two_new_exact_landings(tiles):
    p,f,phone=tiles
    p.steps=8
    p.world.bar=[]
    p.frame.bar=[]
    p.settled=True
    p.cool_down("漏点")
    assert not p.short_taps and p.recovery_left==2
    def verify(expected):
        p.steps+=1
        p.recover_taps("点中",[(f,False)],[(f,False)],expected)
    verify([])
    assert not p.short_taps
    verify([1])
    assert p.recovery_left==2
    verify([])
    verify([])
    assert p.short_taps and not p.recovery_left
    p.brisk.extend([True,True])
    p.cool_down("漏点")
    assert p.recovery_left==4
    phone.m.post_click.assert_not_called()


def test_field_chain_exact_order_and_exclusions(tiles):
    from firstlook_kit.guard import SlotGuard
    from vision import Face,Frame
    import solver
    p,_,ph=tiles
    p.__class__=play.ItemPlayer
    p.slot_guard=SlotGuard()
    faces=[Face(30+100*i,300,79,81,k,fit=3.3) for i,k in enumerate([0,1,0,2,2,1,3])]
    p.frame=Frame(faces,[])
    p.eye.cell=lambda f:(faces.index(f)*10,0)
    s=solver.Situation([solver.Tile(10*i,0,1000,f.kind) for i,f in enumerate(faces)],[],8)
    a=solver.Answer([solver.Option(i,0,0,0) for i in range(len(faces))],[0,2,1,4,5])
    p.world.bar=s.bar
    p.settled=True
    def path():
        return [faces.index(f) for f,_ in p.guarded_line(a,faces,s)[0]]
    assert path()==[0,2,1,4,5]
    p.pile_cells={(20,0)}
    assert path()==[0]
    p.pile_cells.clear()
    faces[2].sure=False
    assert path()==[0]
    faces[2].sure=True
    s.bar=p.world.bar=[0,1,3,4,5]
    assert path()==[0,2]
    p.settled=False
    assert path()==[0]
    p.settled=True
    s.bar=p.world.bar=[]
    p.cool_down("漏点")
    assert path()==[0]
    ph.m.post_click.assert_not_called()


def test_practice_rolling_guard(tiles):
    import sys
    if sys.platform!='darwin':
        pytest.skip('Mac practice player')
    from historical_taps import RollingGrass
    from firstlook_kit.guard import SlotGuard
    from vision import Face,Frame
    import solver
    p,_,ph=tiles
    p.__class__=RollingGrass
    p.flight_limit=6
    p.slot_guard=SlotGuard()
    faces=[Face(30+100*(i%6),300+100*(i//6),79,81,0,fit=3.3) for i in range(12)]
    p.frame=Frame(faces,[])
    p.eye.cell=lambda f:(faces.index(f)*10,0)
    s=solver.Situation([solver.Tile(10*i,0,1000,0) for i in range(12)],[],8)
    a=solver.Answer([solver.Option(i,0,0,0) for i in range(12)],[0])
    p.world.bar=s.bar
    line=p.guarded_line(a,faces,s)[0]
    assert p.rolling and len(line)==12 and p.burst(line,False)==12
    assert p.burst(line,True)<=3
    assert p.burst(line[::-1],False)<=3
    p.pile_cells={(10,0)}
    faces[2].sure=False
    line=p.guarded_line(a,faces,s)[0]
    assert len(line)==9 and not any(f in faces[1:3] for f,_ in line)
    p.cool_down("漏点")
    assert len(p.guarded_line(a,faces,s)[0])==1 and not p.rolling
    ph.m.post_click.assert_not_called()


def test_practice_renew_only_before_dispatch():
    import sys
    if sys.platform!='darwin':
        pytest.skip('Mac practice player')
    from historical_taps import PracticePhone
    ph=object.__new__(PracticePhone)
    ph.recheck=Mock(return_value='fresh')
    with patch.object(play.Phone,'video_click',side_effect=[play.ExpiredClick(),None]) as send:
        ph.video_click(1,2,'old')
        assert send.call_count==2
        send.assert_called_with(1,2,'fresh')
    with patch.object(play.Phone,'video_click',side_effect=play.Halt("moved")) as send:
        with pytest.raises(play.Halt):
            ph.video_click(1,2,'old')
        assert send.call_count==1
    ph.recheck.return_value=None
    with patch.object(play.Phone,'video_click',side_effect=play.ExpiredClick()) as send:
        with pytest.raises(play.ExpiredClick):
            ph.video_click(1,2,'old')
        assert send.call_count==1



@pytest.fixture
def live_pairs(tiles):
    import solver
    from firstlook_kit.guard import SlotGuard
    from vision import Face, Frame
    p, _, phone = tiles
    p.__class__ = play.ItemPlayer
    p.slot_guard = SlotGuard()
    fs = [Face(40+(i%6)*98, 360+(i//6)*96, 79,81,k,fit=3.3)
          for i,k in enumerate((0,0,0,1,1,1,2,3))]
    p.frame = Frame(fs,[])
    p.eye.cell = lambda f:(10*fs.index(f),0)
    s = solver.Situation([solver.Tile(10*i,0,1000,f.kind) for i,f in enumerate(fs)],[],8)
    a = solver.Answer([solver.Option(i,0,0,0) for i in range(len(fs))], [0])
    p.world.bar, p.settled = s.bar, True
    return p,fs,s,a,phone


@pytest.mark.parametrize("mode,n", [("normal",6),("known",1),("pile",1),("reserve",1),
                                   ("uncertain",3),("cooldown",1),("modal",1),
                                   ("used",1),("prior_clear",3),("disabled",1),("item",1)])
def test_field_only_complete_visible_sets(live_pairs, mode, n):
    from copy import deepcopy
    p,fs,s,a,ph = live_pairs
    if mode=="known": a.options[0].route_moves=0
    if mode=="pile": s.tiles[1].pile=9
    if mode=="reserve": s.out=[1]+[0]*7
    if mode=="uncertain": fs[4].sure=False
    if mode=="cooldown": p.cool_down("漏点")
    if mode=="modal": p.guard_next=True
    if mode=="used": p.used=["移出"]
    if mode=="prior_clear": p.clearing=[(3,ph.clock())]
    if mode=="disabled": p.chain_enabled=False
    if mode=="item": p.item_replanned=True
    old=deepcopy((s,a))
    group,best,status=p.guarded_line(a,fs,s)
    assert status=="keep" and len(group)==n
    assert group[0][0] is fs[0] and best.tile==0
    assert (s,a)==old
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize("risk",["moved","changed","bar","step","order","stale","replaced"])
def test_field_link_cannot_be_reused_or_redirected(live_pairs,risk):
    from copy import copy
    p,fs,s,a,ph=live_pairs
    group=p.guarded_line(a,fs,s)[0]
    assert len(group)==6
    if risk=="moved": fs[0].x+=1
    if risk=="changed": fs[1].kind=2
    if risk=="bar": p.world.bar=[0]
    if risk=="step": p.steps+=1
    if risk=="order": group.reverse()
    if risk=="stale": p.frame=copy(p.frame)
    if risk=="replaced": group[1]=(copy(fs[1]),False)
    assert p.press(group,p.canvas)==[]
    assert p.press(group,p.canvas)==[]
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize("hazard", ["none","freshness","target","obstruction","lost","interrupted"])
def test_field_second_press_requires_post_release_video(tiles, hazard):
    from player import Halt
    p,f,ph=tiles
    p.__class__=play.ItemPlayer
    others=[o for o in p.frame.faces if o is not f and o.sure and p.eye.clean(p.canvas,o)]
    target=others[0]
    group=[(f,False),(target,False)]
    p.linked=tuple((o,o.center,o.kind) for o,_ in group)
    p.link_step,p.link_bar,p.link_frame=p.steps,tuple(p.world.bar),p.frame
    p.complete_sets=True
    original=ph.compact_pulse
    def after_release(*args):
        if hazard=="freshness": ph.stream.current.return_value=False
        if hazard=="target": ph.stream.read.return_value[p.inside(target)]=0
        if hazard=="obstruction": ph.stream.read.return_value[:]=0
        if hazard=="lost": ph.stream.read.return_value=None
        if hazard=="interrupted": ph._ready.side_effect=Halt("user moved")
    ph.m.post_click.side_effect=after_release
    if hazard=="interrupted":
        with pytest.raises(Halt):
            p.press(group,p.canvas)
        assert p.pending == group[:1] and len(p.looks)==1 and len(p.slots.hits)==1
    else:
        sent=p.press(group,p.canvas)
        assert len(sent)==(2 if hazard=="none" else 1)
    assert ph.m.post_click.call_count==(2 if hazard=="none" else 1)
    assert not ph._tile_only and not p.linking and not p.linked and ph.compact_pulse==original


def test_field_partial_extension_rolled_back(live_pairs):
    from firstlook_kit import Advice
    p,fs,s,a,ph=live_pairs
    original=p.slot_guard.advise
    def check(state,answer,i):
        if i==4:
            return Advice(None,"review","need_review")
        return original(state,answer,i)
    p.slot_guard.advise=check
    group,_,_=p.guarded_line(a,fs,s)
    assert group==[(fs[i],False) for i in (0,1,2)]
    assert not s.bar and all(t.lit for t in s.tiles)
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize("cap", [3, 4, 5, 6])
def test_live_limit_also_applies_to_extended_triples(live_pairs, cap):
    p, fs, sit, answer, phone = live_pairs
    p.chain_limit = cap
    group = p.guarded_line(answer, fs, sit)[0]
    # Never partially extend the second triple to fill the remaining budget.
    assert len(group) == (6 if cap == 6 else 3)
    answer.line = list(range(6))
    assert len(p.guarded_line(answer, fs, sit)[0]) == cap
    phone.m.post_click.assert_not_called()


def test_history_counts_disjoint_exact_intervals():
    from verification.replay_field_links import historical_merges
    sent = [dict(decision=i, elapsed_ms=j*150) for j,i in enumerate((0,1,2,2,3,4,5,6,7))]
    proposed = {0:[0,1,2], 1:[1,2,2,3], 3:[3,4], 4:[4,5], 6:[6,7]}
    # Start 0 ends inside an existing decision, 3 overlaps 1 and 6 lacks confirmation.
    assert historical_merges(sent, proposed, {0,1,3,4}) == dict(
        groups=2, tiles=6, boundaries=3, historical_gap_seconds=.45)


@pytest.mark.parametrize("stop_at", [2, 5, 6])
def test_live_six_end_to_end_on_saved_board(tiles, stop_at):
    """Exercise the real guard and phone boundary, with only the video and mouse mocked."""
    import solver
    from firstlook_kit.guard import SlotGuard
    p, _, phone = tiles
    p.__class__ = play.ItemPlayer
    p.slot_guard = SlotGuard()
    fs = p.frame.faces
    sit = solver.Situation([solver.Tile(*p.eye.cell(f),1000,f.kind) for f in fs], [], len(p.eye.album.kinds))
    order = (0,5,9,3,4,16)
    ans = solver.Answer([solver.Option(i,0,0,0) for i in order], [0])
    group, _, status = p.guarded_line(ans, fs, sit)
    assert status == "keep" and group == [(fs[i],False) for i in order]
    def read(**kwargs):
        video = p.canvas.copy()
        n = phone.m.post_click.call_count
        assert phone.stream.discard.call_count == n
        phone.stream.token += 1
        if n == stop_at:
            video[p.inside(group[n][0])] = 0
        return video
    phone.stream.read.side_effect = read
    actual = p.press(group,p.canvas)
    assert phone.m.post_click.call_count == stop_at
    assert actual == group[:stop_at]
    assert p.press(group,p.canvas) == []
    assert phone.m.post_click.call_count == stop_at
