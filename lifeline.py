"""救场后的短程穷举，只使用当前能确认的图案和遮挡。新亮牌仍须逐帧核实。"""
from dataclasses import replace
from itertools import combinations

from solver import push
from world import overlap


def routes(s, limit=4):
    """枚举到第一次三消的必要牌和挡牌。键是首张编号，值是该走法最短的消除前缀。"""
    room = min(7-len(s.bar), limit)
    if room <= 0:
        return {}
    visible = {i:t.kind for i,t in enumerate(s.tiles) if t.kind>=0}
    # 每张移出牌单列，返回给求解器时再还原为负的图案编号。
    aside = [-1-k for k,n in enumerate(s.out) for _ in range(n)]
    visible.update({-1-i:-1-k for i,k in enumerate(aside)})
    key = lambda i: i if i>=0 else aside[-1-i]
    blockers = {}
    for i in visible:
        if i<0 or s.tiles[i].lit:
            blockers[i]=set()
            continue
        t=s.tiles[i]
        high={j for j,o in enumerate(s.tiles) if o.z>t.z and overlap((t.x,t.y),(o.x,o.y))}
        blockers[i]=high or {None}  # 暗着却查不出挡牌，禁止假定它已亮。
    by_type = {}
    for i,t in visible.items():
        by_type.setdefault(t,[]).append(i)
    plans = {}
    for t,ids in by_type.items():
        need=3-s.bar.count(t)
        if not 1<=need<=min(len(ids),room):
            continue
        for triple in combinations(ids,need):
            todo=set(triple)
            pending=list(todo)
            while pending and len(todo)<=room:
                i=pending.pop()
                if i not in blockers:
                    break
                more=blockers[i]-todo
                todo.update(more)
                pending.extend(more)
            if pending or len(todo)>room or not todo<=visible.keys():
                continue
            for first in sorted(todo):
                if blockers[first] or (first>=0 and first==s.held):
                    continue
                a=key(first)
                if a in plans and len(plans[a])<=len(todo):
                    continue
                order,bar,left=[],list(s.bar),todo.copy()
                while left:
                    i=first if not order else min((i for i in left if not blockers[i]&left), default=None)
                    if i is None:break
                    order.append(key(i))
                    old=len(bar)
                    bar=push(bar,visible[i])
                    if len(bar)<old:
                        if a not in plans or len(plans[a])>len(order):
                            plans[a]=tuple(order)
                        break
                    if len(bar)>6:break
                    left.remove(i)
    return plans


def _choose(answer, action, path):
    """重新观察后再点第二张。模拟评分只跟对应的首张一起移动。"""
    if answer.line == [action]:
        return answer, None
    opts = sorted(answer.options, key=lambda o:o.tile != action)
    if opts[0].tile != action:
        from solver import Option
        opts.insert(0, Option(action, 0., 0., 0))
    return replace(answer, line=[action], options=opts), path


def _support(s, plan):
    """一组消完后，槽里有几种图案仍能在亮牌或暂存区找到同类。"""
    used = {i for i in plan if i >= 0}
    bar, out = list(s.bar), list(s.out)
    for i in plan:
        if i < 0:
            out[-1-i] -= 1
        bar = push(bar, s.tiles[i].kind if i >= 0 else -1-i)
    free = {t for t,n in enumerate(out) if n}
    for j,t in enumerate(s.tiles):
        if t.kind not in bar or j in used:
            continue
        if t.lit:
            free.add(t.kind)
        else:
            blockers = {k for k,o in enumerate(s.tiles) if o.z>t.z and overlap((o.x,o.y),(t.x,t.y))}
            if blockers and blockers<=used:
                free.add(t.kind)
    return len(set(bar)&free)


def _blind(s):
    """已知牌不能消时，翻有厚度的盲堆。只在新牌有机会凑成三张时考虑它。"""
    room = 7-len(s.bar)
    if room not in (2,3):
        return ()
    bright = {t.kind for i,t in enumerate(s.tiles) if i != s.held and t.lit and t.kind >= 0}
    bright.update(k for k,n in enumerate(s.out) if n)
    rank = []
    for i,t in enumerate(s.tiles):
        if not t.lit or t.kind<0 or t.pile <= 0 or i==s.held or t.x>=1000:
            continue
        # 余两格必须先组成对子。余三格可以再补一次已有单张，或同一盲堆连翻两张。
        can = s.bar.count(t.kind)==1
        hits = set(s.bar)&bright if room==3 else set()
        if can or hits or (room==3 and t.pile>=2):
            rank.append((can, len(hits), t.pile, -i))
    return (-max(rank)[-1],) if rank else ()


def protect(s, answer):
    """道具后核对已知消除路线。对完整解、已得到高置信结论的安全走法不改序。"""
    if (not answer.options or not answer.line or not 3 <= len(s.bar) <= 6
            or answer.options[0].route_moves>=0 or answer.options[0].win>=.999):
        return answer,None
    choices=routes(s)
    old=answer.line[0]
    if not choices:
        probe = _blind(s) if answer.options[0].win < .005 else ()
        if probe and (old!=probe[0] or len(answer.line)>1):
            return _choose(answer,probe[0],probe)
        return answer,None
    ranked={o.tile:i for i,o in enumerate(answer.options)}
    def opens(i):
        if i < 0:
            return 0
        a=s.tiles[i]
        return sum(not o.lit and overlap((o.x,o.y),(a.x,a.y)) for o in s.tiles)
    # 暂存区能随时三消的牌相当于保留的空位。若还有同色埋在盘面下，
    # 先比较另一组不借用暂存区、也不会增加散牌的三消，避免唯一候选被提前锁死。
    if (old < 0 and s.bar.count(-1-old)==2 and any(t.kind==-1-old and not t.lit for t in s.tiles)):
        other = [i for i,p in choices.items() if i>=0 and all(j>=0 and s.tiles[j].x<1000
                 and s.tiles[j].kind==s.tiles[i].kind for j in p) and opens(i)>0]
        if other:
            safe = min(other,key=lambda i:(len(choices[i]),-opens(i),ranked.get(i,len(ranked)),i))
            return _choose(answer,safe,choices[safe])
    shortest=min(map(len,choices.values()))
    pool=[i for i,p in choices.items() if len(p)==shortest]
    if answer.options[0].win<.005 and len({frozenset(choices[i]) for i in pool})>1:
        cache={}
        for i in pool:
            key=tuple(sorted(choices[i]))
            if key not in cache:
                cache[key]=_support(s,choices[i])
        high=max(cache.values())
        pool=[i for i in pool if cache[tuple(sorted(choices[i]))]==high]
    if old in pool:
        safe=old
    else:
        safe=min(pool,key=lambda i:(-opens(i),ranked.get(i,len(ranked)),i<0,i))
    plan=choices[safe]
    if safe==old and (len(answer.line)==1 or tuple(answer.line[:len(plan)])==plan):
        return answer,None
    return _choose(answer,safe,plan)


def after_undo(s, used):
    """六格死局刚撤回，五张全异，已知牌没有三消途径，且不存在能继续揭牌的同色盲堆。"""
    return (used[-1:]==["撤回"] and s.held>=0 and "洗牌" not in used
            and len(s.bar)==len(set(s.bar))==5 and not routes(s)
            and not any(o.lit and o.pile>0 and o.kind in s.bar for o in s.tiles))
