"""Archived test fixtures only. No launcher or device sessions."""
from dataclasses import replace

import cv2
import numpy as np

import play
import solver
from vision import near, Frame
from items import lit_playfield, buttons
from player import Halt, Stop, names, same, among
from world import overlap


class PracticePhone(play.Phone):
    """Only a tile centre on the verified custom board may be dispatched."""
    def __init__(self, *args, **kwargs):
        raise RuntimeError("Offline fixture only")

    recheck = None

    def video_click(self,x,y,sample):
        try:
            super().video_click(x,y,sample)
        except play.ExpiredClick:
            # Only the pre-dispatch age check can raise ExpiredClick.
            # The old frame is never used to retry or to bypass _ready.
            if self.recheck is None or (fresh:=self.recheck(x,y)) is None:
                raise
            super().video_click(x,y,fresh)


class PracticePlayer(play.Plan48Player):
    min_visible = 5

    def rescue(self, *args, **kwargs):
        raise Stop("本次仅测试无道具出牌，已停在当前自制关。")

    # A group is never a list of
    # coordinates to replay: press still reads a fresh board for every target.
    def guarded_line(self, answer, faces, sit):
        result = super().guarded_line(answer, faces, sit)
        line, best, status = result
        if status == "review":
            raise Stop("需要道具评估，结束本轮自制关测试。")
        if (status != "keep" or len(line) != 1 or not self.short_taps
                or not self.local_checks() or self.pending or self.balked
                or self.slow("一口气") or self.slow("接着点")
                or sit.held >= 0 or any(sit.out) or len(self.frame.faces) < self.min_visible
                or self.used or not answer.line or answer.line[0] < 0):
            return result
        first = answer.line[0]
        f, loose = line[0]
        need = 3 - sit.bar.count(f.kind)
        peak = len(sit.bar) + 3*len(self.clearing) + need
        if (need not in (2,3) or peak > 7 or loose or not self.lit(f) or f.kind < 0
                or any(k==f.kind for k,_ in self.clearing)):
            return result
        ids = [first]
        ranked = list(dict.fromkeys([*answer.line[1:], *(o.tile for o in answer.options)]))
        for i in ranked:
            if i in ids or not (0 <= i < min(len(faces), len(sit.tiles))):
                continue
            t, candidate = sit.tiles[i], faces[i]
            if (not t.lit or t.kind != f.kind or t.x >= 1000
                    or (t.pile > 0 and (sum(sit.tiles[j].pile > 0 for j in ids) >= 2
                        or any(sit.tiles[j].pile > 0 and near(candidate,faces[j],1.5)
                               for j in ids)))
                    or candidate.kind != f.kind or not candidate.sure or not self.lit(candidate)
                    or not any(candidate is o for o in self.frame.faces)
                    or self.eye.cell(candidate) != (t.x, t.y)
                    or any(near(candidate, faces[j], 1.) for j in ids)):
                continue
            ids.append(i)
            if len(ids)==need:
                break
        if len(ids)!=need:
            return result
        # Check each prefix on a copy. No invented reveals. A verified full
        # route is not reordered, even if another matching card is visible.
        fixed = best.route_moves >= 0 or answer.options[0].route_moves >= 0
        if fixed and list(answer.line[:need]) != ids:
            return result
        if not fixed:
            # Lower tiles leave first so an airborne tile is less likely to
            # intercept a subsequent tap. Only change order within the set.
            ids.sort(key=lambda i: -faces[i].center[1])
        view = replace(sit, tiles=list(sit.tiles), bar=list(sit.bar))
        for i in ids:
            advice = self.slot_guard.advise(view, answer, i)
            if advice.status != "keep" or advice.pick != i:
                return result
            view.tiles[i] = replace(view.tiles[i], lit=False)
            view.bar = solver.push(view.bar, f.kind)
        group = [(faces[i],False) for i in ids]
        # The seventh slot is safe only on a settled tray where any subset
        # of taps fits and every delivery order of the full set clears it.
        if peak == 7 and not (self.settled and self.matching_finish(group)):
            return result
        if self.burst(group, False) != need:
            return result
        if self.trace:
            self.trace.event("flight_plan", ids=ids, peak=peak, kind=f.kind, after=view.bar)
        return group, best, status

    def uncovered(self):
        # A no-item trial cannot create reserve cards. A tile off the
        # grid on a patched frame needs another observation before planning.
        frame = super().uncovered()
        if frame is not None and frame.loose:
            self.confirmed_canvas = None
            if self.trace:
                self.trace.event("off_grid_retry", count=len(frame.loose))
            return None
        return frame

    def think(self, img):
        if self.frame.loose:
            raise Stop("无道具测试出现网格外牌，停止选牌。")
        return super().think(img)

    previous_batch = ()

    def agree(self, img, now):
        # A just-exposed face may become bright one group late. Keep one
        # bounded batch for provenance, never for deciding what to click.
        self.previous_batch = tuple(self.taken[-3:])
        self.previous_at = self.phone.clock()
        super().agree(img, now)

    def delayed_cell(self, now):
        if (not self.previous_batch or self.pending or not self.taken or self.frame.loose
                or now.loose or len(now.faces) != len(self.frame.faces)+1
                or names(now.bar) != self.world.bar or not self.world.bar
                or not all(f.sure and f.kind>=0 for f in (*now.faces,*now.bar))
                or not all(among(f,now.faces) for f in self.frame.faces)):
            return None
        extra = [f for f in now.faces if not among(f,self.frame.faces)]
        if len(extra)!=1:
            return None
        f = extra[0]
        at = self.eye.cell(f)
        x,y = self.eye.grid.pixel(*at)
        if (not f.whole or abs(f.x-x)+abs(f.y-y) > .4*self.eye.grid.unit
                or any(overlap(at,self.eye.cell(o)) for o in self.frame.faces)
                or any(o.kind==f.kind for o in (*self.taken,*self.previous_batch))
                or not any(overlap(at,self.eye.cell(o)) for o in self.previous_batch)):
            return None
        return at

    def strays(self, now):
        if not super().strays(now):
            return False
        # During watch() all outstanding taps must still follow the original
        # stall rules. During confirm() only a fully accounted tray can pass.
        if (self.pending or not self.previous_batch or not self.local_checks()
                or self.at-self.tapped<1.25 or self.at-self.previous_at>4.
                or not self.aligned(now.bar,self.prior.shape[1])):
            return True
        at = self.delayed_cell(now)
        if at is None:
            return True
        img = self.prior
        self.timed("wait", self.phone.sleep, .09)
        fresh = self.shoot()
        check = self.glance(fresh)
        if (not self.calm(img,fresh) or not same(now,check)
                or self.delayed_cell(check)!=at or self.covered_up(fresh)):
            return True
        if self.trace:
            self.trace.event("delayed_reveal", cell=at)
        return False

    def shifted_triple(self, now, img):
        # Both triples still count as occupied until the second physically
        # starts at slot zero and the rest of the tray is visibly bare.
        if (len(self.clearing) != 2 or self.world.bar or self.pending or self.settled
                or not self.empty_tray or self.empty_tray[:2] != (img.shape,self.eye.rail)
                or now.loose or len(now.bar) not in (2,3)
                or not self.aligned(now.bar,img.shape[1])
                or not same(self.frame, now, bar=False)
                or not all(f.sure and f.kind>=0 for f in now.faces)):
            return False
        (old,since),(new,_) = self.clearing
        if (old == new or names(now.bar) != [new]*len(now.bar)
                or not any(t>=since and sum(k==old for _,k in row)>=2
                           for t,row in self.slots.rows)):
            return False
        wood = img[self.tray_box(img.shape[1],len(now.bar))]
        color = self.empty_tray[2]
        mask = cv2.inRange(wood,tuple(c-17 for c in color),tuple(c+17 for c in color))
        return bool(mask.size and cv2.countNonZero(mask) >= .999*mask.size)

    def confirm(self, brief=False):
        if (brief and self.local_checks() and self.short_taps and self.empty_tray
                and len(self.clearing)==2 and not self.world.bar and not self.pending
                and not self.settled and not self.balked and not self.guard_next):
            start = self.phone.clock()
            previous = None
            # Use the time normally spent asleep. Never free space by time.
            while self.phone.clock() < min(self.tapped+.69, start+.41):
                img = self.next_animation(.009)
                now = self.glance(img)
                if not now.bar and self.at-self.tapped > .49:
                    break
                if not self.shifted_triple(now,img):
                    previous = None
                    continue
                if previous is not None and self.at-previous[0] >= .014:
                    if (self.live() and same(previous[1],now) and not self.covered_up(img)
                            and self.still(previous[2],img,self.tray_box(img.shape[1],0))):
                        old,_ = self.clearing.pop(0)
                        if self.trace:
                            self.trace.event("flight_release", old=old, shown=names(now.bar))
                        return None
                    previous = None
                if previous is None:
                    previous = self.at,now,img
        return super().confirm(brief=brief)

    def video_ready(self):
        if not self.pending:
            return super().video_ready()
        # The previous press discards the old token. Only a new, in-time
        # frame is eligible. read_tile still excludes stacks and rechecks
        # the whole board, and press cancels the tail on any discrepancy.
        return (self.local_checks() and self.short_taps and not self.guard_next
                and not self.balked and not self.clearing and not self.slow("接着点")
                and len(self.frame.faces) >= 5 and len(self.world.bar)+len(self.pending) < 4
                and all(self.ordinary(o, loose) for o, loose in self.pending))

    def read_tile(self, f, loose):
        if self.pending:
            gap = .038 if self.video_ready() and self.ordinary(f,loose) else .022
            remaining = gap - (self.phone.clock() - self.tapped)
            if remaining > 0:
                self.timed("wait",self.phone.sleep,remaining)
        return super().read_tile(f, loose)

    def press(self, group, img):
        if len(group)>1 and self.clearing:
            head = group[0][0]
            crossing = any(t.y < head.y and abs(head.x-t.x)<1.5*t.w for t in self.taken)
            remaining = (.32 if crossing else .23) - (self.phone.clock()-self.tapped)
            if remaining>0:
                self.timed("wait",self.phone.sleep,remaining)
        sent = super().press(group,img)
        if len(group)>1 and len(sent)<len(group) and self.trace:
            self.trace.event("flight_cut", planned=len(group), sent=len(sent))
        return sent

    def watch(self, clicked, after=None, quick=False, *, final=False):
        verdict, img, went = super().watch(clicked, after, quick, final=final)
        if len(clicked)>1 and (went!=clicked or verdict not in ("点中","看清")):
            self.short_taps=False
        return verdict,img,went


class FlightPlayer(PracticePlayer):
    """Bounded trial. Count every new tap against physical space, even triples."""
    flight_limit = 4
    mixed_fast = False
    min_visible = 4

    def guarded_line(self, answer, faces, sit):
        result = super().guarded_line(answer, faces, sit)
        line, best, status = result
        capacity = min(self.flight_limit, 6-len(sit.bar))
        if (status != "keep" or not line or len(line)>=capacity or not self.short_taps
                or self.pending or self.clearing or self.balked or self.guard_next
                or not self.settled or not self.local_checks() or self.used
                or self.slow("一口气") or self.slow("接着点")
                or sit.held >= 0 or any(sit.out) or len(self.frame.faces)<6
                or not answer.line or not answer.options or best.route_moves>=0
                or answer.options[0].route_moves>=0):
            return result
        kind = line[0][0].kind
        if kind<0 or sit.bar.count(kind)+len(line)!=3:
            return result
        view = replace(sit,tiles=list(sit.tiles),bar=list(sit.bar))
        ids = []
        ranked = list(dict.fromkeys([*answer.line, *(o.tile for o in answer.options)]))
        ranked = [i for i in ranked if 0<=i<min(len(sit.tiles),len(faces))]

        def eligible(i, picked):
            f,t = faces[i], view.tiles[i]
            return (t.lit and t.x<1000 and t.kind==f.kind and f.kind>=0 and f.sure
                    and any(f is o for o in self.frame.faces) and self.eye.cell(f)==(t.x,t.y)
                    and not any(near(f,faces[j],1.) for j in picked)
                    and (t.pile<=0 or not any(view.tiles[j].pile>0 and
                         near(f,faces[j],1.5) for j in picked)))

        def add(i):
            advice = self.slot_guard.advise(view,answer,i)
            if advice.status!="keep" or advice.pick!=i:
                return False
            t = view.tiles[i]
            view.tiles[i] = replace(t,lit=False)
            view.bar = solver.push(view.bar,t.kind)
            ids.append(i)
            return True

        for f, loose in line:
            i = next((j for j in ranked if faces[j] is f),None)
            if loose or i is None or not eligible(i,ids) or not add(i):
                return result
        # Only start another set when its entire completion is already visible.
        choices = []
        for k in dict.fromkeys(faces[j].kind for j in ranked if faces[j].kind!=kind):
            needed = 3-view.bar.count(k)
            tail = []
            for j in ranked:
                if faces[j].kind==k and eligible(j,ids+tail):
                    tail.append(j)
                    if len(tail)==needed:
                        break
            if len(tail)!=needed:
                continue
            # Prefer a second set entirely above the first set. The mirror
            # can still show a clear target while the device sees a flying tile.
            tail.sort(key=lambda j: -faces[j].y)
            take = tail[:capacity-len(ids)]
            cross = sum(faces[i].y+0.55*faces[i].h < faces[j].y
                        for i in ids for j in take)
            choices.append((len(take)==needed, -cross, take))
        if choices:
            _,_,take = max(choices,key=lambda x:x[:2])
            order = sorted(ids+take,key=lambda j:-faces[j].center[1])
            # Recheck every actual prefix after interleaving the sets.
            view = replace(sit,tiles=list(sit.tiles),bar=list(sit.bar))
            ids = []
            split = None
            for j in order:
                if not add(j):
                    return result
                if split is None and faces[j].kind not in view.bar:
                    split = len(ids)
            group = [(faces[j],False) for j in ids]
            if self.burst(group, False)!=len(group):
                return result
            if self.trace:
                self.trace.event("chain_plan", ids=ids, split=split,
                                 peak=len(sit.bar)+len(ids), after=view.bar)
            return group, best, status
        return result

    def clear_caption(self, img):
        # The gold-on-black "全消除" sits in the middle of the wooden tray.
        y, pitch = self.eye.rail
        x = img.shape[1]/2
        crop = img[round(y+.07*pitch):round(y+1.27*pitch),
                   round(x-1.45*pitch):round(x+1.45*pitch)]
        if not crop.size:
            return False
        r,g,b = cv2.split(crop)
        return ((.11 < ((r<62)&(g<62)&(b<62)).mean() < .40)
                and ((r>189)&(b<131)&(g>126)).mean() > .24
                and ((r>210)&(g>210)).mean() > .18)

    checking_tile = False

    def covered_up(self, img):
        if not super().covered_up(img):
            return False
        if (not self.checking_tile or not self.local_checks() or len(self.world.bar)>3
                or not (self.clear_caption(img) or self.clear_caption(self.canvas))):
            return True
        # Only subtract tray animation while checking a tile far above it.
        # Keep the original threshold on the rest of the board. This does
        # not confirm a landing, a click, or a free slot.
        y,pitch = self.eye.rail
        top = self.field(img).start
        bottom = round(y-.65*pitch)
        if bottom<=top or any(f.y+f.h >= bottom for f in self.frame.faces):
            return True
        still = img.copy()
        still[bottom:] = self.canvas[bottom:]
        if super().covered_up(still):
            return True
        if self.trace:
            self.trace.event("tray_caption")
        return False


    def prefetch(self):
        # Consume the newest post-click frame at dispatch time.
        self.cancel_preview()

    def read_tile(self, f, loose):
        if (not self.local_checks() or not self.short_taps or self.balked or loose
                or self.guard_next or not f.sure or f.kind<0 or not self.lit(f)
                or len(self.frame.faces)<4 or self.slow("接着点")):
            return super().read_tile(f,loose)
        if self.pending and not (self.mixed_fast and not any(self.brisk)):
            remaining = .061-(self.phone.clock()-self.tapped)
            if remaining>0:
                self.timed("wait", self.phone.sleep, remaining)
        sample = self.timed("capture",self.phone.sample_tile,wait_ms=22)
        if sample is not None and not self.phone.usable(sample,latest=False,limit=21):
            sample = self.timed("capture",self.phone.sample_tile,wait_ms=21)
        if sample is not None and self.phone.usable(sample,latest=False,limit=28):
            img = sample.img
            target = replace(f)
            phase = "tile_roi"
            if ((self.pending or len(self.world.bar)<5) and self.eye.clean(img,target)
                    and self.still(self.canvas,img,self.inside(f),.04)
                    and self.eye._name(img,target)==f.kind and target.sure):
                check = Frame([target],[])
            else:
                check = self.timed("vision",self.eye.look,img,learn=False)
                phase = "tile_live"
            if self.phone.usable(sample,latest=False,limit=28):
                self.phone.use_tile(sample)
                return self.record_frame(img,self.phone.clock(),sample.duration,phase=phase),check,sample
        return self.shoot(),None,None

    def press(self, group, img):
        compact = len(group)>1 and self.local_checks() and self.short_taps
        self.checking_tile = all(not loose and self.lit(f) for f,loose in group)
        self.phone._tile_only = compact
        original = self.phone.compact_pulse
        if (self.mixed_fast and compact and not any(self.brisk) and len(self.world.bar)<4
                and not any(self.eye.cell(f) in self.pile_cells for f,_ in group)):
            self.phone.compact_pulse = (.024,.006)
        try:
            return super().press(group,img)
        finally:
            self.phone.compact_pulse = original
            self.checking_tile = False
            self.phone._tile_only = False



class GrassPlayer(FlightPlayer):
    """A large field of identical faces, above two long piles."""
    batch = ()

    def think(self,img):
        # If the only large set has the same icon as the clearing trio, the
        # generic loop would wait anyway, but only after fixing a one-tap plan.
        # Reconcile first so the next plan can use all available space.
        if (self.short_taps and not self.settled and self.clearing and not self.pending
                and not self.world.bar and self.local_checks()
                and any(sum(f.sure and f.kind==k for f in self.frame.faces)>=6
                        for k,_ in self.clearing)):
            new=self.confirm()
            img=self.canvas if new is None else new
        return super().think(img)

    def guarded_line(self, answer, faces, sit):
        self.batch = ()
        base = super().guarded_line(answer,faces,sit)
        line,best,status = base
        if (not line or status!="keep" or not self.short_taps or self.guard_next
                or self.pending or self.clearing or self.balked or not self.settled
                or not self.local_checks() or self.used or self.slow("一口气")
                or self.slow("接着点") or sit.held>=0 or any(sit.out)
                or len(sit.bar)>2 or best.route_moves>=0 or answer.options[0].route_moves>=0):
            return base
        counts = {}
        for i,t in enumerate(sit.tiles):
            if i>=len(faces) or not t.lit or t.kind<0 or t.pile>0 or t.x>=1000:
                continue
            f=faces[i]
            if (f.sure and f.kind==t.kind and any(f is o for o in self.frame.faces)
                    and self.eye.cell(f)==(t.x,t.y) and self.eye.cell(f) not in self.pile_cells):
                counts.setdefault(f.kind,[]).append(i)
        if not counts:
            return base
        kind=max(counts,key=lambda k:len(counts[k]))
        if len(counts[kind])<6 or any(k!=kind for k in sit.bar):
            return base
        n=min(self.flight_limit,6-len(sit.bar))
        ids=[]
        view=replace(sit,tiles=list(sit.tiles),bar=list(sit.bar))
        # Prefer intact upper rows to positions adjacent to the two moving piles.
        order=sorted(counts[kind],key=lambda j:(round(faces[j].y),faces[j].x))
        row=[j for j in order if faces[j].y-faces[order[0]].y < .35*faces[j].h]
        order=row[::2]+row[1::2]+order[len(row):]
        for i in order:
            if any(near(faces[i],faces[j],1.) for j in ids):
                continue
            advice=self.slot_guard.advise(view,answer,i)
            if advice.status!="keep" or advice.pick!=i:
                return base
            view.tiles[i]=replace(view.tiles[i],lit=False)
            view.bar=solver.push(view.bar,kind)
            ids.append(i)
            if len(ids)==n:
                break
        if len(ids)!=n:
            return base
        ids.sort(key=lambda j:-round(faces[j].y))
        self.batch=tuple(faces[i] for i in ids)
        if self.trace:
            self.trace.event("grass_plan",ids=ids,peak=n+len(sit.bar),after=view.bar)
        return [(f,False) for f in self.batch],best,status

    def burst(self,line,final):
        if (not final and self.batch and len(line)==len(self.batch)
                and self.settled and not self.clearing and self.short_taps
                and len(line)+len(self.world.bar)<=6 and self.local_checks()
                and all(not loose and f is orig and self.lit(f) and f.sure
                        for (f,loose),orig in zip(line,self.batch))):
            return len(line)
        return super().burst(line,final)

    def watch(self,clicked,after=None,quick=False,*,final=False):
        # Repeated equal symbols must reconcile against real vacancies and
        # the final tray. Never infer that the first trio has left by age.
        if self.batch and len(clicked)>3:
            quick=False
        return super().watch(clicked,after,quick,final=final)



class RollingGrass(GrassPlayer):
    """Roll over vacant origins, not a timer or a predicted clear."""
    floor_ms = 94
    window = 6
    rolling = False

    def begin(self):
        img = super().begin()
        # This fixture assumes an empty tray. Require an independently captured
        # second observation of the wood, geometry and entire opening layout.
        if (self.recalled and self.empty_tray and self.phone.stream is not None
                and not self.steps and not self.world.bar and not self.frame.loose
                and len(self.frame.faces)==57 and not self.frame.bar
                and self.empty_tray[:2]==(img.shape,self.eye.rail)):
            fresh = self.shoot()
            check = self.glance(fresh)
            wood = fresh[self.tray_box(fresh.shape[1],0)]
            c = self.empty_tray[2]
            mask = cv2.inRange(wood,tuple(v-17 for v in c),tuple(v+17 for v in c))
            if (mask.size and cv2.countNonZero(mask)==mask.size
                    and self.calm(img,fresh) and same(self.frame,check)
                    and all(f.sure and f.kind>=0 for f in check.faces)
                    and max(sum(f.kind==g.kind for g in check.faces) for f in check.faces)>=55):
                self.recalled=False
                if self.trace:
                    self.trace.event("opening_verified")
        return img

    def guarded_line(self, answer, faces, sit):
        self.rolling = False
        base = super().guarded_line(answer,faces,sit)
        if not self.batch or len(self.batch)<4 or not self.local_checks() or self.flight_limit!=6:
            return base
        kind = self.batch[0].kind
        if any(k!=kind for k in self.world.bar) or self.world.bar!=sit.bar:
            return base
        view = replace(sit,tiles=list(sit.tiles),bar=list(sit.bar))
        ids=[]
        # Pick bottom rows first, alternating between sides within a row.
        valid=[i for i,t in enumerate(sit.tiles) if t.lit and t.x<1000 and
               t.kind==kind and t.pile<=0 and i<len(faces) and faces[i].sure
               and faces[i].kind==kind and any(faces[i] is o for o in self.frame.faces)
               and self.eye.cell(faces[i])==(t.x,t.y) and (t.x,t.y) not in self.pile_cells]
        while valid and len(ids)<54:
            y=max(faces[i].y for i in valid)
            row=sorted((i for i in valid if y-faces[i].y<.3*faces[i].h),
                       key=lambda j:faces[j].x)
            while row:
                i=row.pop(0 if len(ids)%2==0 else -1)
                valid.remove(i)
                if any(near(faces[i],faces[j],1.) for j in ids):
                    continue
                advice=self.slot_guard.advise(view,answer,i)
                if advice.status!="keep" or advice.pick!=i:
                    return base
                view.tiles[i]=replace(view.tiles[i],lit=False)
                view.bar=solver.push(view.bar,kind)
                ids.append(i)
        if len(ids)<7:
            return base
        ids=ids[:len(ids)-(len(ids)+len(sit.bar))%3]
        self.batch=tuple(faces[i] for i in ids)
        self.rolling=True
        if self.trace:
            self.trace.event("roll_plan",ids=ids,window=self.window,floor_ms=self.floor_ms)
        return [(f,False) for f in self.batch],base[1],base[2]

    def burst(self,line,final):
        if (self.rolling and self.batch and not final and self.settled and not self.clearing
                and self.local_checks() and self.short_taps and len(line)==len(self.batch)
                and all(not loose and f is plan and f.kind==self.batch[0].kind
                        and self.lit(f) and f.sure for (f,loose),plan in zip(line,self.batch))):
            return len(line)
        return super().burst(line,final)

    def covered_up(self,img):
        if not (self.rolling and self.checking_tile and self.pending and self.eye.rail):
            return super().covered_up(img)
        # During a mono-colour run ignore only the tray. Everything above
        # it is checked except for the exact footprints of issued orders.
        a=self.field(img).start
        b=round(self.eye.rail[0]-.36*self.eye.rail[1])
        if b<=a or any(f.y+f.h>=b for f in self.batch):
            return True
        diff=cv2.absdiff(img[::4],self.canvas[::4])
        gap=cv2.inRange(diff,(0,0,0),(30,30,30))[:,::4]==0
        for f,_ in self.pending:
            gap[int(f.y/4)-1:int((f.y+1.16*f.h)/4)+2,
                int(f.x/4)-1:int((f.x+f.w)/4)+2]=False
        if gap[a//4:b//4].mean()<=.06:
            return False
        # Match only a scaled copy of this icon, moving below a recent
        # origin. Cap matches by issued presses and leave the rest checked.
        ref=self.batch[0]
        x,y=round(ref.x),round(ref.y)
        patch=self.canvas[y:y+round(ref.h),x:x+round(ref.w)]
        gray=cv2.cvtColor(cv2.resize(img,(gap.shape[1],gap.shape[0])),cv2.COLOR_RGB2GRAY)
        recent=[o for (o,_),t in zip(self.pending,self.hits) if self.phone.clock()-t<1.]
        if not recent:
            return True
        lo=round(min(o.y for o in recent)/4)
        for scale in (1.12,1.0):
            w,h=round(ref.w*scale/4),round(ref.h*scale/4)
            block=cv2.cvtColor(cv2.resize(patch,(w,h)),cv2.COLOR_RGB2GRAY)
            heat=cv2.matchTemplate(gray,block[2:-2,2:-2],cv2.TM_CCOEFF_NORMED)
            yy,xx=np.where((heat>.74)&(heat==cv2.dilate(heat,np.ones((7,7),np.uint8))))
            for u,v in zip(xx,yy):
                if v<lo or v>=b//4 or not recent:
                    continue
                cut=gap[max(0,v-2):v+h,max(0,u-2):u+w]
                if cut.mean()<.48:
                    continue
                cut[:]=False
                recent.pop()
                if gap[a//4:b//4].mean()<=.06:
                    if self.trace:
                        self.trace.event("roll_motion",count=len(self.pending))
                    return False
        return True

    def press(self,group,img):
        if self.rolling and self.floor_ms==40:
            self.phone.compact_pulse = (.024,.006)
            if any(self.brisk):
                self.phone.compact_pulse = play.Phone.compact_pulse
        self.phone.recheck=self.recheck if self.rolling else None
        try:
            return super().press(group,img)
        finally:
            self.phone.recheck=None
            self.phone.compact_pulse=play.Phone.compact_pulse

    def recheck(self,x,y):
        f,loose=self.pending[-1]
        if loose or (x,y)!=f.center or not self.local_checks():
            return None
        sample=self.timed("capture",self.phone.sample_tile,wait_ms=22)
        if sample is None:
            return None
        img=sample.img
        target=replace(f)
        if (not self.still(self.canvas,img,self.inside(f),.04) or not self.eye.clean(img,target)
                or self.eye._name(img,target)!=f.kind or not target.sure or self.covered_up(img)
                or not self.phone.usable(sample,latest=False,limit=24)):
            return None
        self.phone.use_tile(sample)
        self.record_frame(img,self.phone.clock(),sample.duration,phase="roll_renew")
        return sample

    def read_tile(self,f,loose):
        if not self.rolling or not self.pending:
            return super().read_tile(f,loose)
        delay=self.floor_ms/1000-(self.phone.clock()-self.slots.hits[-1][0])
        if delay>0:
            self.timed("wait",self.phone.sleep,delay)
        deadline=self.phone.clock()+.135
        while self.phone.clock()<deadline and self.local_checks():
            sample=self.timed("capture",self.phone.sample_tile,wait_ms=23)
            if sample is None:
                continue
            img=sample.img
            if not self.phone.usable(sample,latest=False,limit=25):
                continue
            # A click may be in flight but it cannot still be at the
            # original location when its slot in this window is reused.
            n=len(self.pending)-self.window+1
            if n>0 and any(self.still(self.looks[j],img[self.inside(o)],part=.18)
                           for j,(o,_) in enumerate(self.pending[:n])):
                continue
            target=replace(f)
            if (not self.still(self.canvas,img,self.inside(f),.04)
                    or not self.eye.clean(img,target) or self.eye._name(img,target)!=f.kind
                    or not target.sure):
                continue
            if self.covered_up(img):
                continue
            if self.phone.usable(sample,latest=False,limit=24):
                self.phone.use_tile(sample)
                frame=self.record_frame(img,self.phone.clock(),sample.duration,phase="tile_roll")
                return frame,Frame([target],[]),sample
        # Empty pool forces press() to discard the tail, never an unchecked retry.
        return self.shoot(),Frame([],[]),None

    def watch(self,clicked,after=None,quick=False,*,final=False):
        if not self.rolling:
            return super().watch(clicked,after,quick,final=final)
        # No exponential subset search. All origins were independent and
        # had the same type. Match each vacancy and the exact remainder.
        prior=None
        last=None
        while self.phone.clock()-self.tapped<4.5:
            img=self.next_animation(.026)
            age=self.phone.clock()-self.tapped
            if age<.52:
                continue
            now=self.glance(img)
            stable=(last is not None and self.calm(prior,img) and same(last,now))
            prior,last=img,now
            if (not stable or now.loose or self.missing(self.frame,self.taken,now)
                    or not all(f.kind>=0 and f.sure for f in now.faces+now.bar)):
                continue
            went=[(f,l) for f,l in clicked if not among(f,now.faces)]
            if len(went)!=len(clicked) and age<1.25:
                continue
            if self.missing(self.frame,[f for f,_ in went],now):
                continue
            if any(self.still(self.canvas,img,self.inside(f),.18) for f,_ in went):
                continue
            want=self.world.bar[:]
            for f,_ in went:
                want=solver.push(want,f.kind)
            if names(now.bar)!=want or (want and not self.aligned(now.bar,img.shape[1])):
                continue
            if len(went)==len(clicked):
                return "点中",img,went
            self.short_taps=False
            return ("漏点" if went else "没点中"),img,went
        raise Stop("连续点击未能核清牌面及槽位，停止。")
