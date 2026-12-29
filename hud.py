"""原生状态卡。绘制只在小窗进程里，离线预览与实际显示共用同一套代码。"""
from __future__ import annotations

import math
from functools import lru_cache

import AppKit as A
import Quartz as Q

W, H, M = 380, 512, 20
MINT, SKY, GOLD, CORAL = "64F1D0", "6EBFFF", "FFCA68", "FF946A"
WHITE, MUTED = "F6FAFF", "B0BDCF"


@lru_cache(80)
def colour(code, a=1.):
    return A.NSColor.colorWithSRGBRed_green_blue_alpha_(
        *(int(code[k:k+2],16)/255 for k in (0,2,4)), a)


@lru_cache(384)
def styled(text, size, weight, ink, alpha, numeric):
    font = (A.NSFont.monospacedDigitSystemFontOfSize_weight_ if numeric
            else A.NSFont.systemFontOfSize_weight_)(size,weight)
    return A.NSAttributedString.alloc().initWithString_attributes_(text, {
        A.NSFontAttributeName:font, A.NSForegroundColorAttributeName:colour(ink,alpha)
    })


def label(s,x,y,size=13,ink=WHITE,weight=0.,align=0,width=0,number=False,alpha=1.):
    """y 为行中心。数字用等宽数字，右对齐时位数变化不牵动其他元素。"""
    t=styled(str(s),size,weight,ink,alpha,number)
    if width and t.size().width>width:
        while len(s)>1:
            s=s[:-1]
            t=styled(s+"…",size,weight,ink,alpha,number)
            if t.size().width<=width:break
    w,h=t.size().width,t.size().height
    t.drawAtPoint_((round(2*(x-align*w))*.5,round(2*y-h)*.5))
    return w


def rect(x,y,w,h,r):
    return A.NSBezierPath.bezierPathWithRoundedRect_xRadius_yRadius_(((x,y),(w,h)),r,r)


def fill(x,y,w,h,r,ink,opacity):
    colour(ink,opacity).setFill()
    rect(x,y,w,h,r).fill()


@lru_cache(36)
def gradient(a,b,op1=1.,op2=1.):
    return A.NSGradient.alloc().initWithStartingColor_endingColor_(colour(a,op1),colour(b,op2))


def line(ctx,pts,w,ink,opacity=1.):
    Q.CGContextSetStrokeColorWithColor(ctx,colour(ink,opacity).CGColor())
    Q.CGContextSetLineWidth(ctx,w)
    Q.CGContextBeginPath(ctx)
    Q.CGContextMoveToPoint(ctx,*pts[0])
    for p in pts[1:]:
        Q.CGContextAddLineToPoint(ctx,*p)
    Q.CGContextStrokePath(ctx)


# The card only draws in the child process. All coordinates below are points.
ICE, AMBER, JADE = "8CD9FF", "FFCA87", "81E2C1"
def glow(x, y, radius, ink, alpha):
    gradient(ink, ink, alpha, 0.).drawFromCenter_radius_toCenter_radius_options_(
        (x, y), 0., (x, y), radius, 0)


def face(ctx, solid):
    plate = rect(.5, .5, W-1, H-1, 22.5)
    A.NSGraphicsContext.saveGraphicsState()
    plate.addClip()
    gradient("192E43", "0B1422", 1. if solid else .87, 1. if solid else .92).drawInRect_angle_(((0, 0), (W, H)), 72)
    glow(265, 23, 254, "539BD1", .11)
    A.NSGraphicsContext.restoreGraphicsState()
    colour(WHITE, .22).setStroke()
    plate.setLineWidth_(.8)
    plate.stroke()


def ring(ctx, x, y, r, ink, alpha, width=1.):
    Q.CGContextSetStrokeColorWithColor(ctx, colour(ink, alpha).CGColor())
    Q.CGContextSetLineWidth(ctx, width)
    Q.CGContextStrokeEllipseInRect(ctx, ((x-r, y-r), (2*r, 2*r)))


def dot(x, y, r, ink, alpha=1.):
    fill(x-r, y-r, 2*r, 2*r, r, ink, alpha)


def polygon(ctx, pts, ink, alpha, edge=None):
    Q.CGContextBeginPath(ctx)
    Q.CGContextMoveToPoint(ctx, *pts[0])
    for p in pts[1:]:
        Q.CGContextAddLineToPoint(ctx, *p)
    Q.CGContextClosePath(ctx)
    Q.CGContextSetFillColorWithColor(ctx, colour(ink, alpha).CGColor())
    if edge:
        Q.CGContextSetLineWidth(ctx, .52)
        Q.CGContextSetStrokeColorWithColor(ctx, colour(*edge).CGColor())
    Q.CGContextDrawPath(ctx, Q.kCGPathFillStroke if edge else Q.kCGPathFill)


def notice(state,elapsed,now):
    if state.ask:
        headline = "操作提示"
        reason = state.ask
        if "关闭弹窗" in reason and "自动继续" in reason:
            headline = "请关闭弹窗"
            reason = "在镜像窗口中关闭弹窗。\n牌面重新出现后会自动继续。"
        return headline,reason,f"已等待 {max(0,int(now-state.asked))} 秒"
    if state.end is not None:
        if state.good and state.now.get("won"):
            return "全部消除",f"本关共走 {state.now.get('steps',0)} 步", "本关用时 "+elapsed
        if state.good:
            return "本次结束",state.end,""
        if "动了鼠标" in state.end:
            return "检测到鼠标移动","请保留当前牌局。\n准备好后再次启动即可。",""
        if "窗口被挡住" in state.end or "镜像已移开" in state.end:
            return "镜像窗口已移开","请将镜像窗口移回前台，\n再重新启动。",""
        return "暂停出牌",state.end,""
    return "", "", ""


def bitmap(w, h, scale, draw):
    rep = A.NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None,w*scale,h*scale,8,4,True,False,A.NSDeviceRGBColorSpace,0,0)
    rep.setSize_((w,h))
    buffer = A.NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep)
    ctx = buffer.CGContext()
    previous = A.NSGraphicsContext.currentContext()
    try:
        A.NSGraphicsContext.setCurrentContext_(A.NSGraphicsContext.graphicsContextWithCGContext_flipped_(ctx,True))
        Q.CGContextTranslateCTM(ctx,0,h)
        Q.CGContextScaleCTM(ctx,1,-1)
        Q.CGContextClearRect(ctx,((0,0),(w,h)))
        draw(ctx)
    finally:
        A.NSGraphicsContext.setCurrentContext_(previous)
    return rep


def blit(ctx, rep, alpha=1., dy=0.):
    Q.CGContextSaveGState(ctx)
    Q.CGContextTranslateCTM(ctx,0,H+dy)
    Q.CGContextScaleCTM(ctx,1,-1)
    Q.CGContextSetAlpha(ctx,alpha)
    Q.CGContextDrawImage(ctx, ((0,0),(W,H)),rep.CGImage())
    Q.CGContextRestoreGState(ctx)


@lru_cache(1)
def symbols():
    from pathlib import Path
    url = A.NSURL.fileURLWithPath_(str(Path(__file__).with_name("hud_symbols.png")))
    src = Q.CGImageSourceCreateWithURL(url, None)
    if not src:
        return ()
    atlas = Q.CGImageSourceCreateImageAtIndex(src, 0, None)
    if not atlas:
        return ()
    return tuple(Q.CGImageCreateWithImageInRect(atlas, ((64*k, 0), (64, 64))) for k in range(15))


def symbol(ctx, icons, k, x, y, size, tilted=False, opacity=1.):
    i = icons[k] if 0 <= k < len(icons) else -1
    if i < 0 or i >= len(symbols()):
        ring(ctx, x, y, size*.13, "6586A3", .82, 1.)
        return
    Q.CGContextSaveGState(ctx)
    Q.CGContextTranslateCTM(ctx, x, y)
    if tilted:
        Q.CGContextConcatCTM(ctx, Q.CGAffineTransformMake(1., .25, -.43, .69, 0., 0.))
    Q.CGContextScaleCTM(ctx, 1, -1)
    Q.CGContextSetAlpha(ctx, opacity)
    Q.CGContextDrawImage(ctx, ((-size/2, -size/2), (size,size)), symbols()[i])
    Q.CGContextRestoreGState(ctx)


LIFT = 96


class Plane:
    """Parallel projection, anchored to the outer grid even as the board empties."""
    def __init__(self, board, bounds):
        l,t,r,b = bounds
        w,h = r-l+8,b-t+8
        self.scale = min(1.18, 328/(3.59*w+1.76*h), 171/(.9*w+1.66*h))
        self.cx, self.cy = (l+r)/2, (t+b)/2
        self.extent = l-4,t-4,r+4,b+4
        self.board = board
        self.icons = board.get("icons", ())

    def point(self, x, y, z):
        u,v = (x-self.cx)*self.scale, (y-self.cy)*self.scale
        return 190+3.59*u-1.76*v, 266+.9*u+1.66*v-z

    def quad(self, x, y, z):
        return [self.point(x+dx,y+dy,z) for dx,dy in
                ((-3.54,-3.54),(3.54,-3.54),(3.54,3.54),(-3.54,3.54))]

    def sheet(self, ctx, z):
        l,t,r,b = self.extent
        pts = [self.point(x,y,z) for x,y in ((l,t),(r,t),(r,b),(l,b))]
        polygon(ctx, pts, "529DEA", .06 if z else .16, ("96CDF5",.52))
        for x in range(l+8, r, 8):
            line(ctx, [self.point(x,t,z),self.point(x,b,z)], .45, ICE,.15)
        for y in range(t+8, b, 8):
            line(ctx, [self.point(l,y,z),self.point(r,y,z)], .45, ICE,.15)
        line(ctx,pts[1:],.78,"ADD9FC",.72)
        return pts

    def slab(self, ctx, tile, z, dark=False, hot=False):
        x,y,k = tile
        u,v = self.point(x,y,z)
        if hot:
            glow(u,v,29, MINT,.46)
        top = self.quad(x,y,z)
        base = self.quad(x,y,z-(3 if dark else 5)*self.scale)
        polygon(ctx,[top[3],top[2],base[2],base[3]],
                "345177" if dark else ("41B6A2" if hot else "7599BC"), .86)
        polygon(ctx,[top[2],top[1],base[1],base[2]],
                "263E61" if dark else ("359485" if hot else "476D94"), .91)
        polygon(ctx,top,"467DC1" if dark else ("89F6D7" if hot else "CBE6FB"),
                .57 if dark else .97, ("9ECFFF" if dark else WHITE,.83))
        self.symbol(ctx, k, u, v, dark)

    def symbol(self, ctx, k, u, v, dark):
        symbol(ctx, self.icons, k, u, v, (15 if dark else 17)*self.scale, True, .61 if dark else .98)

    def static(self, ctx, moving):
        lower = self.sheet(ctx,0)
        for u,v in lower:
            line(ctx, [(u,v),(u,v-LIFT)], .65, ICE,.27)
            dot(u,v,1.45,ICE,.8)
        for layer in ("dark","bright"):
            if layer == "bright":
                self.sheet(ctx,LIFT)
            ids = self.board.get(layer+"_ids", ())
            cells = [(x,y,ids[i] if i<len(ids) else -1,d)
                     for i,(x,y,d) in enumerate(self.board[layer])]
            for x,y,k,d in sorted(cells,key=lambda p:.9*p[0]+1.66*p[1]):
                if layer == "dark":
                    self.slab(ctx,(x,y,k),-min(4,d)*1.6,True)
                elif (x,y,k) not in moving:
                    self.slab(ctx,(x,y,k),LIFT)

    def rise(self, ctx, moving, age):
        for i,tile in enumerate(moving):
            x,y,_ = tile
            u,v = self.point(x,y,0)
            q = min(1.,max(0.,(age-.022*i)/.46))
            f = q*q*(3-2*q)
            fade = max(0., min(1., (.9-age)/.38))
            if fade:
                polygon(ctx,self.quad(x,y,0),MINT,.22*fade,(MINT,.9*fade))
                line(ctx,[(u,v),(u,v-f*LIFT)],1.1,MINT,.65*fade)
                dot(u,v,2,MINT,fade)
            self.slab(ctx,tile,f*LIFT+math.sin(q*math.pi)*9,hot=True)


def header(ctx, steps, elapsed):
    for dy in (9,4):
        line(ctx,[(22,25+dy),(31,29.5+dy),(40,25+dy)],1.5,ICE)
    line(ctx,[(22,22),(31,17.5),(40,22),(31,26.5),(22,22)],1.5,ICE)
    label("牌层透视",49,25,16,WHITE,.41)
    label(f"第 {steps} 步",280,25,14,"CDDBEC",.29,1,number=True)
    line(ctx,[(295,19),(295,31)],.8,WHITE,.24)
    label(elapsed,359,25,15,WHITE,.35,1,number=True)


def recap(ctx, state, board):
    line(ctx,[(22,370),(358,370)],.7,"9FC7ED",.26)
    if not state.recap:
        label("正在对照上下两层" if board["dark"] else "正在跟踪牌面变化",
              190,435,16,"CADAED",.23,.5)
        return
    step,items = state.recap
    label(f"回看第 {step} 步",23,400,13,ICE,.29)
    label(f"翻开 {len(items)} 张已识别的暗牌",23,434,17.5,WHITE,.41)
    label("图案与位置均吻合",23,472,12,JADE,.24)
    for j,(_,_,k) in enumerate(items[:4]):
        x = 305 if len(items)==1 else 269+54*(j%2)
        y = 437 if len(items)<=2 else 412+51*(j//2)
        fill(x-21,y-21,42,42,12,"458F90",.26)
        colour(MINT,.37).setStroke()
        p=rect(x-21,y-21,42,42,12)
        p.setLineWidth_(.72)
        p.stroke()
        if j == 3 and len(items)>4:
            label(f"+{len(items)-3}",x,y,16,JADE,.35,.5)
            break
        symbol(ctx,board.get("icons",()),k,x,y,35)
        dot(x+16,y+16,7.8,"0E2333")
        dot(x+16,y+16,6,JADE)
        line(ctx,[(x+13,y+16),(x+15.5,y+18.5),(x+19.5,y+14)],1.5,"143942")


def message(ctx,state,now,mode,elapsed):
    title,reason,footer = notice(state,elapsed,now)
    good = mode == "won"
    if good:
        title,reason,footer = "全部消除",f"本关共走 {state.now.get('steps',0)} 步", "本关用时 "+elapsed
    elif not title:
        title = state.stage(now)
    tone = JADE if good else AMBER if mode=="notice" else ICE
    glow(190,182,138,tone,.13)
    ring(ctx,190,182,36,tone,.37)
    ring(ctx,190,182,29,tone,.83,1.55)
    if good:
        line(ctx,[(177,182),(187,192),(204,173)],3,tone)
    elif mode=="notice":
        line(ctx,[(190,169),(190,187)],2.6,tone)
        dot(190,195,1.75,tone)
    else:
        for i in (-1,0,1):
            dot(190+11*i,182,2.3,tone)
    label(title,190,262,21,tone,.4,.5,335)
    rows = [p[i:i+21] for p in reason.splitlines() for i in range(0,len(p),21)]
    for index,part in enumerate(rows[:5]):
        label(part+("…" if index==4 and len(rows)>5 else ""),190,309+index*25,15,WHITE,.12,.5,336)
    label(footer,190,461,14,MUTED,.2,.5)


class Renderer:
    """Render stationary layers once per observation. Only revealed cards move."""
    def __init__(self, scale=2):
        self.scale = scale
        self.current = self.board = self.plane = self.back = None
        self.until = 0.

    def active(self, now):
        return now < self.until

    def draw(self,state,now,begin,motion,solid=False,reduce_motion=False):
        ctx = A.NSGraphicsContext.currentContext().CGContext()
        if self.back is None:
            self.back = bitmap(W,H,self.scale,lambda c:face(c,solid))
        blit(ctx,self.back)
        secs = state.elapsed(now,begin)
        elapsed = f"{secs//60:02d}:{secs%60:02d}"
        header(ctx,state.now.get("steps",0),elapsed)
        board = state.now.get("board")
        mode = state.mode(now)
        self.until = 0.
        if mode != "map" or not board or not state.activity.bounds:
            message(ctx,state,now,mode,elapsed)
            return
        for x,color,text in ((23,"CBE6FB",f'明牌  {len(board["bright"])}'),
                             (114,"548BD1",f'已识别暗牌  {len(board["dark"])}'),
                             (268,JADE,"刚翻开")):
            fill(x,52,9,9,2,color,1.)
            label(text,x+16,56,12.5,"CDDBEC",.22,number=True)
        age = now - state.rise_at
        moving = state.revealed if not reduce_motion and 0 <= age < 1.08 else ()
        if self.board is not board or self.moving != moving:
            self.board, self.moving = board, moving
            self.plane = Plane(board,state.activity.bounds)
            self.current = bitmap(W,H,self.scale,lambda c:self.plane.static(c,moving))
        blit(ctx,self.current)
        if moving:
            self.plane.rise(ctx,moving,age)
            self.until = state.rise_at + 1.08
        recap(ctx,state,board)



def paint(state, now, begin, motion, solid=False, reduce_motion=False):
    Renderer(3).draw(state, now, begin, motion, solid, reduce_motion)


def preview(path,kind="play"):
    """Draw a sample with no live window, capture or controls."""
    from panel import State
    state = State()
    state.take({"now":{"level":"第二关","reset":True}},0)
    if kind != "wait":
        bright = [(x,y,0) for y in (4,12,28,36,52) for x in (4,12,28,36)]
        dark = [(8,8,0),(24,8,0),(12,24,0),(32,32,0),(32,48,1)]
        data = dict(steps=138,left=108,action="出牌中",groups=44,
                    board=dict(bright=bright, dark=dark, marker=(28,12),
                               unique=kind=="tight", aside=False, clears=1))
        state.take({"now":data},100)
    if kind=="ask": state.take({"say":"\a请在镜像窗口里关闭弹窗，看到牌后会自动继续。"},93)
    if kind=="stop": state.take({"end":"你动了鼠标，已停止。","good":False},107)
    if kind=="won": state.take({"now":dict(won=True, steps=246,left=0,groups=82,items=0)},109)
    if kind=="flow":
        for i in range(1,6):
            state.take({"now":dict(steps=138+3*i,groups=44+i)},99+1.9*i)
    now = 1.25 if kind=="wait" else 109
    rep = bitmap(W,H,3,lambda _: paint(state,now,0,(1 if kind=="won" else .56,0),True))
    if not rep.representationUsingType_properties_(A.NSBitmapImageFileTypePNG,{}).writeToFile_atomically_(str(path),True):
        raise OSError(path)


if __name__=="__main__":
    import sys
    preview(*sys.argv[1:])
