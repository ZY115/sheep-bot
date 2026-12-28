"""Exercise only local pure policies, the synthetic judge and simulated phones."""
from dataclasses import replace
from itertools import combinations
from types import SimpleNamespace
from unittest.mock import Mock, patch
import sys

import pytest

import lifeline
import play
import solver
from player import Stop
from plan48 import inventory as inv
from plan48.rescue import PlannedRescue
from verification.items.table import Board


@pytest.mark.parametrize("tray", [[0,1,2,3], [0,0,1,2], [0,1,2,3,4], [0,0,1,2,3], [0,0,1,1,2,3]])
def test_shuffle_matches_exhaustive_sampling(tray):
    population = [0,0,0,1,1,2,4,4,4,5,5,5]
    counts = [population.count(k) for k in range(6)]
    for out in ([], [1], [0,3], [5,5]):
        aside = [out.count(k) for k in range(6)]
        for draws in range(len(population)+1):
            trials = list(combinations(population,draws))
            success = sum(any(3-tray.count(k)<=min(7-len(tray),sample.count(k)+aside[k])
                              for k in range(6)) for sample in trials)
            assert inv.chances(tray,aside,counts,draws) == pytest.approx(success/len(trials))


def test_undo_covers_revealed_tile_and_blocks_instant_repick():
    s = solver.Situation([solver.Tile(1,0,8,0),solver.Tile(12,0,8,1)], [0,1,2,3,4,5],6,
                         past=[(0,0,10,5)],last=0,last_kind=5)
    q = inv.after_undo(s)
    assert s.tiles[0].lit and s.bar[-1]==5
    assert q.bar==[0,1,2,3,4] and not q.tiles[0].lit and q.tiles[1].lit
    assert q.held==2 and not q.past
    assert inv.project(q,[2]) is None and inv.project(q,[0]) is None
    assert inv.after_undo(replace(s,last=-1)) is None


def test_seventh_card_inserts_before_leftmost_three_move():
    s = solver.Situation([solver.Tile(0,0,10,1)], [0,1,2,3,4,5], 6, out=[1,0,0,0,0,0])
    assert inv.project(s,[0]) is None
    q = inv.project(s,[0],seventh=True)
    assert q.bar == [0,1,1,2,3,4,5]
    revived = inv.move_left(q,revive=True)
    assert revived.bar == [2,3,4,5] and revived.out == [1,2,0,0,0,0]
    assert inv.project(revived,[-2,-2]).bar[-2:] == [1,1]
    assert inv.project(revived,[-2,-2,-2]) is None


def test_real_judge_reversal_and_stack():
    b=Board([(0,0,2,0),(0,0,1,1)]+[(10*j,0,1,j) for j in range(2,10)],7)
    b.take(0)
    assert 1 in b.active
    b.item("撤回")
    assert 1 not in b.active and 0 in b.active and b.observe()[0].held>=0
    for pick in (2,0,1,3,4,5):
        b.take(pick)
    b.item("移出")
    b.take(6)
    b.take(7)
    b.take(8)
    # Three new reserve cards cover the original ones after the seventh.
    assert sum(b.observe()[0].out)==3
    b.take(9,seventh=True)
    b.item("复活")
    assert list(map(len,b.aside))==[2,2,2]
    s,ids=b.observe()
    assert sum(s.out)==0 and len(ids)==3
    b.take(ids[0])
    assert sum(b.observe()[0].out)==1


def test_known_clear_and_complete_solution_exclude_early_shuffle():
    s = solver.Situation([solver.Tile(0,0,10,0),solver.Tile(8,0,10,0)], [0,1,2,3,4], 6)
    assert lifeline.routes(s) and not inv.early(s,["移出"],{"洗牌"})
    a = solver.Answer([solver.Option(0,0,0,1,route_moves=0)],line=[0,1])
    assert inv.arrange(s,a,["移出"],{"洗牌"})==(a,None)
    assert inv.recommend(s,a,{"移出"})==(a,None)


def test_early_shuffle_over_waiting_for_a_pairless_last_slot():
    s=solver.Situation([solver.Tile(i*10,0,10,i+5) for i in range(6)], [0,1,2,3,4], 15)
    a=solver.Answer([solver.Option(0,0,0,1)],line=[0])
    assert inv.arrange(s,a,["移出"],{"洗牌"})==(a,"early")
    assert inv.arrange(s,a,["移出"],set())==(a,None)
    assert inv.arrange(s,a,[],{"移出","洗牌"})==(a,None)
    assert not inv.early(replace(s,mixed=True),["移出"],{"洗牌"})
    assert not inv.early(replace(s,tiles=[solver.Tile(0,0,10)]),["移出"],{"洗牌"})
    solved=replace(a,options=[replace(a.options[0],route_moves=0)])
    assert inv.arrange(s,solved,["移出"],{"洗牌"})==(solved,None)


def test_known_undo_beats_an_uncertain_shuffle_without_changing_raw_score():
    s=solver.Situation([solver.Tile(20,0,10,1),solver.Tile(30,0,10,1)], [0,1,2,3,4,5], 6,
                       past=[(0,0,12,5)],last_kind=5,last=0)
    raw=solver.Answer([],shuffle=.9,undo=.1)
    planned,why=inv.recommend(s,raw,{"洗牌","撤回"})
    assert why=="undo_route" and planned.undo==.1 and planned.shuffle<0 and raw.shuffle==.9
    assert inv.recommend(s,replace(raw,undo=-1),{"洗牌"})[1] is None


def test_planned_shuffle_rechecks_inventory_and_observation(monkeypatch):
    def face(k):
        return SimpleNamespace(kind=k,sure=True)
    seen=[face(6),face(7)]
    s = solver.Situation([solver.Tile(10*i,0,10,f.kind) for i,f in enumerate(seen)],
                         [0,1,2,3,4], 8, held=0)
    a = solver.Answer([solver.Option(1,0,0,1)],line=[1])
    p=SimpleNamespace(used=["移出","撤回"], denied=set(), world=SimpleNamespace(bar=s.bar),
                      pending=[], clearing=[], settled=True, trace=None, canvas=object(),
                      frame=SimpleNamespace(faces=seen,loose=[],bar=list(map(face,s.bar))))
    helper=PlannedRescue(Mock(),Mock())
    monkeypatch.setattr("plan48.rescue.buttons",lambda img:{n:(0,0,n=="洗牌") for n in ("移出","撤回","洗牌")})
    assert helper.plan(p,s,a) is a and helper.early_shuffle(p,s)
    assert not helper.early_shuffle(p,replace(s))
    assert helper.evaluate(p,s,p.canvas).shuffle==0
    p.pending=[object()]
    with pytest.raises(Stop):
        helper.evaluate(p,s,p.canvas)
    p.pending=[]
    seen[-1].sure=False
    assert not helper.early_shuffle(p,s)
    seen[-1].sure=True
    p.denied.add("洗牌")
    assert not helper.early_shuffle(p,s)
    p.denied.clear()
    helper.tried.add("洗牌")
    assert not helper.early_shuffle(p,s)


def test_last_item_proof_excludes_other_resources_and_possible_matches():
    from plan48.terminal import pointless
    s=solver.Situation([solver.Tile(20,0,10,6)], [0,1,2,3,4,5], 7,
                       past=[(0,0,12,5)],last_kind=5,last=0)
    for item,used in [("洗牌",["移出","撤回"]),("撤回",["移出","洗牌"])]:
        assert pointless(s,used,{item},allow_revive=False)==item
        assert pointless(s,used,{item},allow_revive=True) is None
        assert pointless(s,["移出"],{"撤回","洗牌"},allow_revive=False) is None
        assert pointless(replace(s,fog=[(1,1)]),used,{item},allow_revive=False) is None
        assert pointless(replace(s,bar=[0,0,2,3,4,5]),used,{item},allow_revive=False) is None
    q=replace(s,out=[1,0,0,0,0,0,0])
    assert pointless(q,["移出","洗牌"],{"撤回"},allow_revive=False) is None
    q=replace(s,tiles=[solver.Tile(20,0,10,2)])
    assert pointless(q,["移出","洗牌"],{"撤回"},allow_revive=False) is None


def test_last_shuffle_detection_stops_without_granting_revival():
    p=SimpleNamespace(used=["移出","撤回"],trace=None,session=None,rollouts=240,threads=1,steps=120)
    helper=PlannedRescue(Mock(),Mock())
    helper.player=p
    s=solver.Situation([solver.Tile(20,0,10,6)], [0,1,2,3,4,5], 7)
    trial=replace(s,shuffles=1)
    with patch.object(solver,"decide",return_value=solver.Answer([],shuffle=0)):
        with pytest.raises(Stop,match="保留道具"):
            helper.score_items(p,s,trial,{"洗牌"})
        helper.allow_revive=True
        assert helper.score_items(p,s,trial,{"洗牌"}).shuffle==0
    assert not helper.tried and not helper.final_attempt


def test_new_switch_is_single_game_and_has_no_implicit_grants():
    def parse(*flags):
        with patch.object(sys,"argv",["play.py","go","--plan48-items",*flags]), \
                patch.object(play,"cmd_go") as launch, patch.object(play,"connect") as phone:
            play.main()
            phone.assert_not_called()
            return launch.call_args.args[0]
    args=parse("--auto-rescue")
    assert args.plan48 and args.blind and args.tries==1 and args.think==0
    assert not (args.share_self or args.auto_revive or args.revive_ad or args.no_items)
    for bad in ("", "--auto-rescue --plan48", "--auto-rescue --steps 0", "--auto-rescue --tries 2",
                "--auto-rescue --resume-stuck x", "--auto-rescue --think 1", "--auto-rescue --no-items",
                "--auto-rescue --revive-ad", "--auto-rescue --shuffle 2"):
        with pytest.raises(SystemExit):
            parse(*bad.split())


def test_planned_simulated_phone_uses_available_move(tmp_path):
    from test_auto_rescue import setup
    from test_items import finish, SAY, words
    phone,_=setup()
    p=play.ItemPlayer(phone,log=None,home=tmp_path,say=SAY)
    p.on_stuck=PlannedRescue(phone,words(phone),SAY)
    assert finish(p)=="won"
    assert p.used==["移出"] and not phone.sent
    assert p.given==(0,0,0) and p.threads==1 and p.rollouts==240
