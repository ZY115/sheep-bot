"""Offline, mocked controls only. The captured solver answers never send a click."""
from dataclasses import replace
from itertools import permutations
from threading import Event
from unittest.mock import Mock, patch

import pytest
import numpy as np

import play
import solver
from field_policy import flight_history, safe_window
from test_window_stream import tiles, live_pairs
from vision import Dim, Face, Frame


@pytest.mark.parametrize('base,flying,extra,allowed',[
    ([0,0,1,1,2],[1],[0],True), ([0,1,2],[1,1],[0,0],True),
    ([0,1,2],[1,1,3],[0],False), ([0,1,2,3,4],[],[5],False),
    ([0,1,2,3],[],[0,0,1],False), ([0],[],[1,1,1,1,1,1],False),
    ([2],[1,0],[0,1,1,0],True), ([],[],[1]*6,True),
    ([1,1,2,2,3,3],[],[3],True), ([],[],[-1],False), ([0,0,0],[],[2],False),
    ([0,1],[0,0,1],[1,2,2],False), ([],[],[],False)])
def test_proof_covers_any_missing_or_delayed_tap(base,flying,extra,allowed):
    assert safe_window(base,flying,extra) is allowed
    if allowed:
        # Any subset and its delivery order is a prefix of a permutation.
        for order in set(permutations(flying+extra)):
            row=base.copy()
            for k in order:
                assert len(row) < 6 or row.count(k) == 2
                row=solver.push(row,k)
                assert len(row)<=6 and len(set(row))<6


def flight(p,fs,s):
    p.settled=False
    p.taken=[replace(fs[-1],kind=1)]
    p.slots.click(0.,1,[0,0,1,1,2])
    p.clearing=[(1,0.)]
    s.bar=p.world.bar=[0,0,2]


@pytest.mark.parametrize('risk',['ok','history','bar','miss','unknown','moved','replanned',
                                'no_stream','pile','item','changed_kind','reused','reserve'])
def test_across_clear_needs_the_identical_head_and_a_proven_window(live_pairs,risk):
    p,fs,s,a,ph=live_pairs
    flight(p,fs,s)
    if risk=='history': p.slots.hits[0][2][0]=2
    if risk=='bar': p.world.bar=[0,2,0]
    if risk=='miss': p.brisk.append(True)
    if risk=='unknown': fs[3].sure=False
    if risk=='no_stream': ph.stream=None
    if risk=='pile': p.pile_cells={p.eye.cell(fs[0])}
    if risk=='item': p.used=['移出']
    if risk=='reserve': s.out=[1]+[0]*7
    allowed=p.continue_clear(s,fs,a)
    assert allowed is (risk in {'ok','moved','replanned','changed_kind','reused'})
    if allowed:
        if risk=='moved': fs[0].x+=1
        if risk=='replanned': p.item_replanned=True
        if risk=='changed_kind': fs[0].kind=1
        if risk=='reused': p.steps+=1
        line,_,status=p.guarded_line(a,fs,s)
        assert (line==[(fs[0],False)] and status=='keep') is (risk=='ok')
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize('fault',['none','timing','moved','profile','focus','identity','extra','pair','alien','drift'])
def test_crossing_fresh_sample_or_no_send(live_pairs,fault):
    p,fs,s,a,ph=live_pairs
    flight(p,fs,s)
    assert p.continue_clear(s,fs,a)
    group=p.guarded_line(a,fs,s)[0]
    row=[replace(fs[0],kind=k) for k in [0,0,2]]
    if fault=='pair': row.pop(0)
    if fault=='alien': row[-1].kind=7
    p.aligned=Mock(return_value=fault!='drift')
    p.eye.look=Mock(return_value=Frame(fs,row))
    p.eye.clean=Mock(return_value=True)
    p.eye._name=Mock(return_value=0)
    p.scars=Mock(return_value=[])
    if fault=='timing': ph.stream.current.return_value=False
    if fault=='moved': ph.stream.read.return_value[p.inside(fs[0])]=0
    if fault=='profile': p.eye._name.return_value=1
    if fault=='focus': ph._ready.side_effect=play.Halt("pause")
    if fault=='identity': p.check_identity=Mock(side_effect=play.Halt("level"))
    if fault=='extra': p.eye.look.return_value=Frame(fs+[Face(1,1,80,80,2)],row)
    if fault in ('identity','focus'):
        with pytest.raises(play.Halt):
            p.press(group,p.canvas)
    else:
        result=p.press(group,p.canvas)
        assert len(result)==int(fault=='none')
    assert ph.m.post_click.call_count==int(fault=='none')


def test_ordered_two_sets_keep_the_solver_prefix(live_pairs):
    p,fs,s,a,ph=live_pairs
    p.world.bar=s.bar=[0,1,2]
    a.line=[0,1,3,4]
    line,_,status=p.guarded_line(a,fs,s)
    assert status=='keep' and [fs.index(f) for f,_ in line]==a.line
    assert p.burst(line,False)==4
    a.line=[0,1,3,6]
    line=p.guarded_line(a,fs,s)[0]
    assert [fs.index(f) for f,_ in line]==a.line and p.burst(line,False)==4
    # Every subset can be delivered as a prefix of one of these orders.
    for order in set(permutations(f.kind for f,_ in line)):
        row=s.bar.copy()
        for k in order:
            assert len(row)<6 or row.count(k)==2
            row=solver.push(row,k)
            assert len(row)<=6 and len(set(row))<6
    p.source_enabled=False
    line=p.guarded_line(a,fs,s)[0]
    assert len(line)<4
    p.source_enabled=True
    p.world.bar=s.bar=[0,1,2,3]
    a.line=[0,3,6]
    assert len(p.guarded_line(a,fs,s)[0])<3
    ph.m.post_click.assert_not_called()


@pytest.mark.parametrize('fault',['ok','not_seen','weak','wrong_cell','above','blur','poster',
                                'shift','stale','same_place','loose','pile','obstruction'])
def test_previously_seen_icon_needs_independent_evidence(tiles,fault):
    p,_,ph=tiles
    p.__class__=play.ItemPlayer
    g=p.eye.grid
    f=Face(*g.pixel(8,8),g.face_w,g.face_h,1,fit=3.3)
    t=replace(f,x=f.x+4*g.unit,y=f.y+4*g.unit)
    p.frame=Frame([t],[])
    p.pending=[(t,False)]
    p.dims=[Dim(8,8,1,.68,0)]
    view=Frame([f],[])
    stream=ph.stream
    imgs=[p.canvas.copy() for _ in range(4)]
    views=[Frame([replace(f)],[]) for _ in imgs]
    if fault=='not_seen': p.dims=[]
    if fault=='weak': p.dims[0].seen=.19
    if fault=='wrong_cell': p.dims[0].row+=1
    if fault=='above': p.dims[0].depth=1
    if fault=='blur': views[-2].faces[0].sure=False
    if fault=='poster': f.whole=False
    if fault=='shift': views[-1].faces[0].x+=20
    if fault=='same_place': t.x,t.y=f.x,f.y
    if fault=='loose': view.loose=[f]
    if fault=='pile': p.pile_cells={p.eye.cell(t)}
    if fault=='obstruction': imgs[2][p.inside(f)]=0
    step=.005 if fault=='stale' else .02
    p._origin_frames=[(step*i,stream,i+1,img,views[i]) for i,img in enumerate(imgs)]
    assert p.confirmed_reveal(f,view) is (fault=='ok')
    ph.m.post_click.assert_not_called()


def test_preview_never_mutates_the_real_album(tiles):
    p,_,_=tiles
    eye=p.eye
    eye.album.odd=[(4.,np.ones((2,2)))]
    eye._ref=p.canvas.copy()
    eye._judged={(1,2):{b'key':1}}
    worker=eye.reader(hidden=True)
    worker.album.odd.clear()
    worker.album.kinds[0][:]=0
    worker._ref[:]=0
    worker._judged[(1,2)][b'key']=3
    assert eye.album.odd and eye.album.kinds[0].any() and eye._ref.any()
    assert eye._judged[(1,2)][b'key']==1


@pytest.mark.parametrize('fault',['none','album','board','step','slots','shift','grid'])
def test_prepare_on_separate_copy_while_confirming(tiles,fault):
    p,_,ph=tiles
    p.__class__=play.ItemPlayer
    p.review_mode="off"
    k=p.frame.faces[0].kind
    p.world.bar=[k,k,1,2]
    p.settled=False
    p.clearing=[(3,0.)]
    p.taken=[replace(p.frame.faces[-1],kind=3)]
    p.slots.click(0.,3,[k,k,1,2,3,3])
    p.trace=Mock()
    p.trace.measure.side_effect=lambda stage,fn,*a,**kw:fn(*a,**kw)
    ready,reading=Event(),Event()
    def scan(*a,**kw):
        ready.set()
        assert reading.wait(2)
        return [],{}
    def confirm(brief):
        assert brief and ready.wait(2)
        if fault=='album': p.eye.album.version+=1
        if fault=='step': p.steps+=1
        if fault=='shift': p.frame.faces[0].x+=2
        if fault=='grid': p.eye.grid.y0+=3
        if fault=='slots': p.world.bar=[]
        p.settled=True
        p.clearing=[]
        reading.set()
        return p.canvas if fault=='board' else None
    p.confirm=confirm
    p.prefetch=Mock()
    a=solver.Answer([solver.Option(0,.5,.1,2)],[0])
    p.ask=Mock(return_value=a)
    assert p.can_overlap()
    with patch.object(play.Eye,'below',side_effect=scan), patch.object(play.Player,'think',return_value='fresh') as again:
        result=p.plan_during_clear(p.canvas,[])
        assert again.call_count==int(fault!='none')
        if fault=='none':
            assert result[0] is a and result[1][0] is p.frame.faces[0]
            assert result[2].bar==p.world.bar
        else:
            assert result=='fresh'
    ph.m.post_click.assert_not_called()



@pytest.mark.parametrize("fault",["none","same_token","changed","wrong_prior","no_plate"])
def test_watch_same_icon_only_after_stable_video(tiles,fault):
    p,_,ph=tiles
    p.__class__=play.ItemPlayer
    g=p.eye.grid
    lower=Face(*g.pixel(8,8),g.face_w,g.face_h,1,fit=3.3)
    origin=replace(lower, x=lower.x+4*g.unit, y=lower.y+4*g.unit)
    p.frame=Frame([origin],[])
    p.pending=[(origin,False)]
    p.taken=[origin]
    p.dims=[Dim(8,8,2 if fault=='wrong_prior' else 1,.69,0)]
    p.world.bar=[]
    p.looks=[np.zeros_like(p.canvas[p.inside(origin)])]
    p.tapped=0
    p.live=lambda:True
    p.strays=lambda *_:False
    p.left=lambda *_:True
    p.calm=lambda *_:False
    p.glance=lambda _:Frame([lower],[])
    p.eye.look=Mock(return_value=Frame([lower],[]))
    t=[0.]
    ph.clock=lambda:t[0]
    ph.last_capture='quartz' if fault=='no_plate' else 'stream'
    ph.stream.token=1
    class End(Exception):
        pass
    def advance(delay):
        t[0]+=.021
        if t[0]>.12:
            raise End
        if fault!='same_token':ph.stream.token+=1
        p.at=t[0]
        img=p.canvas.copy()
        if fault=='changed':
            img[p.inside(lower)]=0
        return img
    p.next_animation=advance
    if fault=='none':
        verdict,_,went=p.watch(p.pending,quick=True)
        assert verdict=='看清' and len(went)==1 and .06<=t[0]<.12
    else:
        with pytest.raises(End):
            p.watch(p.pending,quick=True)
    assert not p._origin_frames
    ph.m.post_click.assert_not_called()


def test_multitap_unchanged_origin_only_samples_tray(live_pairs):
    p,fs,s,a,ph=live_pairs
    p.pending=[(x,False) for x in fs[:2]]
    p.taken=fs[:2]
    p.looks=[p.canvas[p.inside(x)].copy() for x in fs[:2]]
    p.live=lambda:True
    p.tray_sample=Mock(return_value=[])
    p.glance=Mock(side_effect=AssertionError('should not scan the board'))
    t=[0.]
    ph.clock=lambda:t[0]
    class End(Exception):
        pass
    def advance(delay):
        t[0]+=.02
        if t[0]>.07:
            raise End
        img=p.canvas.copy()
        img[p.inside(fs[0])]=0
        return img
    p.next_animation=advance
    with pytest.raises(End):
        p.watch(p.pending,quick=True)
    assert p.tray_sample.call_count==3 and p.world.bar==[]
    ph.m.post_click.assert_not_called()
