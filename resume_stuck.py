"""只恢复显式指定的本局公开记录。图案、亮牌、槽位和画面有一项不符就停。"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from items import buttons
from player import Stop, names
from vision import Eye, Face, Grid
from world import Layout, Pick, Spot, World


class Stuck:
    def __init__(self, directory: Path):
        self.source = directory.name
        with (directory/"对局.jsonl").open(encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        self.run_id = rows[0].get("run_id") if rows else None
        if not rows or rows[0].get("event") != "start":
            raise Stop("指定的记录缺少本局开始事件，未点击。")
        end = self.end = rows[-1]
        self.plan = p = next(r for r in reversed(rows) if r["event"] == "plan")
        self.sit = s = p["situation"]
        self.cal = next(r for r in reversed(rows) if r["event"] == "calibration")
        # 仅允许旧版在首次移出领取过程中中断，且从未发出分享、复活或确认过道具。
        rescue = [x for x in rows if x["event"] == "rescue"]
        stopped_move = (end["result"] == "stopped" and end["error"] == "Stop"
                        and [x["action"] for x in rescue] == ["item_compare", "evaluate", "try", "item_tap"]
                        and all(x["item"] == "移出" and x["step"] == end["step"] for x in rescue[-2:])
                        and end["step"] > 0 and not end["conflicts"] and end["first"] == 0)
        lost = end["result"] == "lost" and end["error"] == "Lost"
        if not (rows[0]["blind"] and end["event"] == "end" and (lost or stopped_move)
                and not end["used"] and not end["pending"]
                and not end["log_errors"] and not p["answer"]["options"]
                and not end["layout"]["complete"] and end["step"] == p["step"]
                and len(end["bar"]) == 6 and end["bar"] == s["bar"]
                and s["hidden"] == -1 and not any(s["out"])
                and not s["moves"] and not s["shuffles"] and not s["undos"]
                and len(s["past"]) == end["step"] == sum(s["cleared"]) + 6):
            raise Stop("记录不是未使用道具的六格死局，未接管。")
        self.load_board(directory)
        if not self.lit or any(s["bar"].count(k) >= 2 for _, _, k in self.lit):
            raise Stop("原局仍能直接三消或记录缺失，未接管。")

    def load_board(self, directory):
        end, p, s = self.end, self.plan, self.sit
        self.ref = cv2.cvtColor(cv2.imread(str(directory/f"{end['step']:03d}-卡住.jpg")), cv2.COLOR_BGR2RGB)
        eye = self.eye = Eye()
        for key in ("size", "cut", "rail"):
            setattr(eye, key, tuple(self.cal[key]) if self.cal[key] else None)
        eye.bar, eye.grid = Face(**self.cal["bar"]), Grid(**p["grid"])
        with np.load(directory/"图案模板.npz", allow_pickle=False) as a:
            eye.album.kinds = list(a["rgb"])
            eye.album.count = list(map(int, a["count"]))
            eye.album.whole = list(map(bool, a["whole"]))
        eye.album.version = p["album_version"]
        self.lit = sorted((t["x"], t["y"], t["kind"]) for t in s["tiles"] if t["lit"])

    def verify(self, img):
        if self.ref.shape == img.shape and buttons(img):
            board = np.s_[int(.19*len(img)):int(.897*len(img)), :]
            diff = cv2.absdiff(self.ref[board], img[board])
            if diff.mean() < 6 and (diff.max(axis=2) > 36).mean() < .022:
                f = self.eye.look(img, learn=False)
                if (not f.loose and names(f.bar) == self.end["bar"]
                        and sorted((*self.eye.cell(o), o.kind) for o in f.faces) == self.lit):
                    return f
        raise Stop("当前画面、亮牌或槽位与指定残局不符，未点击。")

    def apply(self, player, img):
        frame = self.verify(img)
        s, layout = self.sit, self.end["layout"]
        w = World(Layout([tuple(x) for x in layout["opening"]], [Spot(**x) for x in layout["spots"]]))
        gone = [x for x in w.layout.spots if x.gone]
        if [[x.x, x.y, 3000-x.level, x.kind] for x in gone] != s["past"]:
            raise Stop("已经翻开的牌与记录不符，未点击。")
        w.taken = player.steps = self.end["step"]
        w.bar = names(frame.bar)
        w.cleared = {int(k): n for k, n in self.end["cleared"].items()}
        if s["last"] >= 0:
            spot = gone[s["last"]]
            if spot.kind != s["last_kind"] or spot.kind not in w.bar:
                raise Stop("最后一张牌与记录不符，未点击。")
            w.last = Pick(spot.kind, spot)
        w.conflicts = self.end["conflicts"]
        w.mind = tuple(self.plan["answer"]["mind"])
        player.eye, player.world, player.frame = self.eye, w, frame
        if player.trace:
            player.trace.event("resume", source=self.source, taken=w.taken, lit=len(self.lit), bar=w.bar)
            player.trace.event("calibration", rail=self.eye.rail, bar=self.eye.bar, size=self.eye.size,
                               cut=self.eye.cut, observed=frame.bar, grid=self.eye.grid)
        player.say(f"已核对第 {w.taken} 步的 {len(self.lit)} 张亮牌和全部槽位，继续本局。")
        return img
