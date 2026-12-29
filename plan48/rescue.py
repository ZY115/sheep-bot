"""Single-game bridge. All UI actions and grants stay in AutoRescue."""
from auto_rescue import AutoRescue, NAMES, buttons
from player import Stop, names
import solver
import lifeline
from . import inventory, terminal


class PlannedRescue(AutoRescue):
    early_event = "reserve_space"
    early_text = "当前找不到已知三消路线，提前洗牌保留空格。"
    proposed = None
    reviewing = None

    def available(self, player):
        spots = buttons(player.canvas)
        if not spots:
            return set()
        return {n for n in NAMES if spots[n][2]} - self.tried - set(player.used) - player.denied

    def plan(self, player, sit, answer):
        self.proposed = None
        if not answer.options or len(sit.bar) not in (3, 4, 5):
            return answer
        if not player.used and len(sit.bar) != 5:
            return answer
        usable = self.available(player)
        adjusted, reason = inventory.arrange(sit, answer, player.used, usable)
        if reason == "early":
            self.proposed = sit
        if reason and player.trace:
            player.trace.event("item_plan", reason=reason, available=sorted(usable),
                               slots=len(sit.bar), original=answer.line, selected=adjusted.line)
        return adjusted

    def early_shuffle(self, player, sit):
        if (sit is None or sit is not self.proposed or any((sit.moves, sit.shuffles, sit.undos))
                or not player.used or sit.bar != player.world.bar or len(sit.bar) not in (4, 5)):
            return False
        # The regular play loop calls this both before and after confirm().
        # Recheck every visible face before allowing the non-six-slot exception.
        frame = player.frame
        seen = frame.faces + frame.loose
        if not seen or not all(f.sure and f.kind >= 0 for f in seen):
            return False
        if player.settled and (names(frame.bar) != sit.bar or not all(f.sure for f in frame.bar)):
            return False
        visible = sorted([t.kind for t in sit.tiles if t.lit]
                         + [k for k, n in enumerate(sit.out) for _ in range(n)])
        if visible != sorted(names(seen)):
            return False
        usable = self.available(player)
        return inventory.MOVE in player.used and inventory.early(sit, player.used, usable)

    def review_slots(self, player, sit, answer, faces):
        # Same rescue path (including the second observation), never a seventh tap.
        self.reviewing = sit
        try:
            return player.rescue(player.canvas, answer, faces, sit)
        finally:
            self.reviewing = None
            self.early_move = False

    def evaluate(self, player, sit, img):
        if sit is None or sit is not self.reviewing:
            return super().evaluate(player, sit, img)
        self.player = player
        self.final_attempt = self.just_undone = self.early_move = False
        frame = player.frame
        if (not player.settled or player.pending or player.clearing or sit.held >= 0
                or any((sit.moves, sit.shuffles, sit.undos)) or len(sit.bar) != 5
                or len(set(sit.bar)) != 5 or sit.bar != player.world.bar or names(frame.bar) != sit.bar
                or frame.loose or any(sit.out) or any(t.x >= 1000 for t in sit.tiles)
                or not all(f.sure and f.kind >= 0 for f in frame.bar + frame.faces)
                or [(t.x, t.y, t.kind) for t in sit.tiles if t.lit] !=
                   [(*player.eye.cell(f), f.kind) for f in frame.faces]):
            raise Stop("已拦下第六种单牌，当前牌面不符合提前移出的条件。")
        if (inventory.MOVE not in self.available(player) or lifeline.routes(sit)
                or not lifeline.routes(inventory.move_left(sit))):
            raise Stop("已拦下第六种单牌，道具规划未确认移出能带来新的消除路线，已暂停。")
        self.early_move = True
        self.event("slot_review_move", bar=sit.bar)
        return solver.Answer([], move_out=0.)

    def score_items(self, player, sit, trial, usable):
        raw = solver.decide(trial, 0, player.rollouts, player.threads, seed=player.steps+1,
                            session=getattr(player.trace, "session", player.session))
        if not raw.options:
            item = terminal.pointless(sit, player.used, usable, allow_revive=self.allow_revive)
            if item:
                self.event("save_last_item", item=item, bar=sit.bar)
                raise Stop(f"按当前牌面，最后一次{item}也无法在满槽前消除，保留道具并停止。")
        adjusted, reason = inventory.recommend(sit, raw, usable, used=player.used)
        if reason == "keep_room":
            self.say("撤回能多留一个空格，回盘后重新比较洗牌和消除。")
        elif reason in ("keep_pair", "preserve_pair"):
            self.say("撤回会损失对子，保留对子洗牌。")
        self.event("item_compare", reason=reason or "solver", available=sorted(usable),
                   move=raw.move_out, undo=raw.undo, shuffle=raw.shuffle,
                   original=raw.after, selected=adjusted.after)
        return adjusted
