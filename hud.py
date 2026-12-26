"""原生状态卡。绘制只在小窗进程里，离线预览与实际显示共用同一套代码。"""
from __future__ import annotations

import math
from functools import lru_cache

import AppKit as A
import Quartz as Q

W, H, M = 306, 206, 20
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


def face(ctx,solid):
    # 对比度由本层保证，窗口外的桌面只透出很淡的一层颜色。
    frame=rect(.5,.5,W-1,H-1,23)
    A.NSGraphicsContext.saveGraphicsState()
    frame.addClip()
    gradient("1A2332","0C101A",1. if solid else .88,1. if solid else .92).drawInRect_angle_(((0,0),(W,H)),68)
    gradient("398A95","398A95",.21,0.).drawFromCenter_radius_toCenter_radius_options_(
        (249.,29.),0.,(249.,29.),138.,0)
    gradient("345EB1","345EB1",.17,0.).drawFromCenter_radius_toCenter_radius_options_(
        (24.,H+28.),0.,(24.,H+28.),157.,0)
    A.NSGraphicsContext.restoreGraphicsState()
    colour(WHITE,.19).setStroke()
    frame.setLineWidth_(.85)
    frame.stroke()


def gauge(ctx,part,ink=MINT,won=False,scan=None):
    x,y,r=243.,94.,34.5
    start=-math.pi*.5
    if scan is not None:
        start += math.tau * ((scan * .62) % 1)
        part = .26 + .065 * math.sin(math.tau * scan * .62)
    end=start+2*math.pi*min(1.,max(0.,part))
    Q.CGContextSetLineCap(ctx,Q.kCGLineCapRound)
    # 暗底和内侧刻度，前景从蓝到薄荷绿。
    Q.CGContextSetLineWidth(ctx,7.)
    Q.CGContextSetStrokeColorWithColor(ctx,colour(WHITE,.095).CGColor())
    Q.CGContextStrokeEllipseInRect(ctx,((x-r,y-r),(2*r,2*r)))
    Q.CGContextSetStrokeColorWithColor(ctx,colour(WHITE,.22).CGColor())
    Q.CGContextSetLineWidth(ctx,.8)
    Q.CGContextBeginPath(ctx)
    for j in range(40):
        a=start+2*math.pi*j/40
        v,u=math.cos(a),math.sin(a)
        q=r+5.5
        Q.CGContextMoveToPoint(ctx,x+q*v,y+q*u)
        q+=3. if j%5==0 else 1.
        Q.CGContextAddLineToPoint(ctx,x+q*v,y+q*u)
    Q.CGContextStrokePath(ctx)
    if part>0:
        A.NSGraphicsContext.saveGraphicsState()
        Q.CGContextBeginPath(ctx)
        Q.CGContextSetLineWidth(ctx,7.)
        Q.CGContextAddArc(ctx,x,y,r,start,end,False)
        Q.CGContextReplacePathWithStrokedPath(ctx)
        Q.CGContextClip(ctx)
        gradient(ink,SKY).drawFromPoint_toPoint_options_((x-4,y-r),(x+8,y+r),3)
        A.NSGraphicsContext.restoreGraphicsState()
        if part<.999:
            px,py=x+r*math.cos(end),y+r*math.sin(end)
            fill(px-4,py-4,8,8,4,ink,.9)
            fill(px-2,py-2,4,4,2,WHITE,.96)
    if scan is not None:
        for i,j in ((-1,-1),(-1,1),(1,-1),(1,1)):
            line(ctx,[(x+5*i,y+10*j),(x+10*i,y+10*j),(x+10*i,y+5*j)],1.7,WHITE,.94)
        dy=5*math.sin(math.tau*scan*.85)
        line(ctx,[(x-7,y+dy),(x+7,y+dy)],1.8,ink)
    elif won:
        line(ctx,[(x-10,y),(x-3,y+7),(x+11,y-8)],3.,ink)
    else:
        pct=min(99,max(0,round(100*part)))
        label(f"{pct}%",x,y,16,WHITE,.28,.5,number=True)


def clock(ctx,x,y):
    Q.CGContextSetStrokeColorWithColor(ctx,colour(MUTED,.95).CGColor())
    Q.CGContextSetLineWidth(ctx,1.15)
    Q.CGContextStrokeEllipseInRect(ctx,((x-5.5,y-5.5),(11.,11.)))
    line(ctx,[(x,y-3.3),(x,y+.2),(x+2.5,y+1.7)],1.15,MUTED)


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


def paint(state,now,begin,motion,solid=False,reduce_motion=False):
    ctx=A.NSGraphicsContext.currentContext().CGContext()
    Q.CGContextSetLineCap(ctx,Q.kCGLineCapRound)
    Q.CGContextSetLineJoin(ctx,Q.kCGLineJoinRound)
    face(ctx,solid)
    data=state.now
    timer=state.elapsed(now,begin)
    elapsed=f"{timer//60:02d}:{timer%60:02d}"
    title=data.get("level") or "羊了个羊"
    if data.get("game",1)>1:title+=" · 第 %s 局"%data["game"]
    won=bool(data.get("won"))
    alert=bool(state.ask or state.end is not None and not state.good)
    ink=GOLD if alert else MINT
    fill(M-3,19,14,14,7,ink,.13)
    fill(M+.5,22.5,7,7,3.5,ink,1.)
    tw=label(title,M+18,25.7,13.5,WHITE,.29,width=102)
    tw2=label(elapsed,W-M,25.8,13.5,WHITE,.15,1,number=True)
    cx=W-M-tw2-12
    clock(ctx,cx,26)
    status_x=M+29+tw
    line(ctx,[(status_x,21),(status_x,31)],1,WHITE,.20)
    label(state.stage(now),status_x+11,25.8,12,ink,.16,width=max(12,cx-status_x-23))
    headline,reason,foot=notice(state,elapsed,now)
    total=int(data.get("steps",0))
    used=max(0,min(7,int(data.get("bar",0))))
    part,amount=motion
    if headline and (not won or alert):
        label(headline,M,68,24,WHITE,.34)
        if len(reason)>75:reason=reason[:74]+"…"
        r=styled(reason,13.5,0.,WHITE,.88,False)
        r.drawWithRect_options_(((M,94),(W-2*M,72)),A.NSStringDrawingUsesLineFragmentOrigin | A.NSStringDrawingTruncatesLastVisibleLine)
        label(foot or f"已走 {total} 步    ·    卡槽 {used} / 7",M,181,12,MUTED,.14)
        return
    elif won:
        label("全部消除",M,86,30,WHITE,.36)
        label(f"本关共走 {total} 步",M,122,13,MUTED,.13)
        gauge(ctx,part,MINT,True)
    elif data.get("left") is None:
        label("准备出牌",M,85,26,WHITE,.29)
        label("请保持牌面可见",M,120,13,MUTED)
        start=state.since if state.since is not None else begin
        gauge(ctx,0.,scan=0. if reduce_motion else min(8.,max(0.,now-start)))
    else:
        left=max(0,int(data["left"]))
        label("预计剩余",M,59,12,MUTED,.16)
        tw=label(str(left),M-1,92,43,WHITE,.32,number=True)
        label("张",M+tw+6,101,14,WHITE,.14)
        label(f"已走 {total} 步",M,126,13,MUTED,.16)
        gauge(ctx,part)
    line(ctx,[(M,145.25),(W-M,145.25)],.5,WHITE,.18)
    label("卡槽",M,162,12.5,WHITE,.21)
    tint=CORAL if used>=6 else GOLD if used==5 else MINT
    used_text=str(used) if "bar" in data else "–"
    label(f"{used_text} / 7",M+35,162,12.5,tint if used else MUTED,.26,number=True)
    chance=data.get("chance","")
    if won: minor=f"平均每张 {timer/total:.2f} 秒" if timer and total else ""
    elif used>=6:minor="仅余一格"
    elif chance.startswith("估计胜率") and re_chance(chance): minor=chance
    else: minor="移动鼠标可暂停"
    label(minor,W-M,162,11.5,tint if used>=6 else MUTED,.06,1,width=158)
    gap=5
    wide=(W-2*M-6*gap)/7.
    for i in range(7):
        x=M+(wide+gap)*i
        fill(x,177,wide,9,4.5,WHITE,.117)
        v=min(1.,max(0.,amount-i))
        if v<=0:continue
        p=rect(x,177,wide,9,4.5)
        if v<.999:fill(x,177,wide,9,4.5,tint,v)
        else:gradient(tint,SKY if used<5 else "FFAC67",1.,.94).drawInBezierPath_angle_(p,64.)
        if v>.85:fill(x+4,178,wide-8,.5,.25,WHITE,.38)


def re_chance(chance):
    import re
    return re.fullmatch(r"估计胜率 [0-9]+(\.[0-9]+)?%",chance) is not None


def preview(path,kind="play"):
    """只画一张状态卡。不会读取桌面、镜像、录屏权限或控制鼠标。"""
    from panel import State
    app=A.NSApplication.sharedApplication()
    app.setActivationPolicy_(A.NSApplicationActivationPolicyAccessory)
    state=State()
    data=dict(level="第二关",steps=138,left=108,action="连点 3 张",bar=4)
    if kind=="tight":data.update(steps=216,left=30,bar=6,action="核对卡槽")
    if kind=="wait":data=dict(level="第一关")
    if kind=="won":data.update(won=True,steps=246,left=0,bar=0)
    state.take({"now":data},0)
    if kind=="ask": state.take({"say":"\a请在镜像窗口里关闭弹窗，看到牌后会自动继续。"},93)
    if kind=="stop":state.take({"end":"你动了鼠标，已停止。再运行一次，会接着玩。","good":False},107)
    if kind=="won":
        state.cleared_at=132
        state.take({"end":"两关都打完了。","good":True},132)
    part=data.get("steps",0)/max(1,data.get("steps",0)+data.get("left",0))
    scale=3
    rep=A.NSBitmapImageRep.alloc().initWithBitmapDataPlanes_pixelsWide_pixelsHigh_bitsPerSample_samplesPerPixel_hasAlpha_isPlanar_colorSpaceName_bytesPerRow_bitsPerPixel_(
        None,W*scale,H*scale,8,4,True,False,A.NSDeviceRGBColorSpace,0,0)
    rep.setSize_((W,H))
    buffer=A.NSGraphicsContext.graphicsContextWithBitmapImageRep_(rep)
    ctx=buffer.CGContext()
    A.NSGraphicsContext.saveGraphicsState()
    try:
        A.NSGraphicsContext.setCurrentContext_(A.NSGraphicsContext.graphicsContextWithCGContext_flipped_(ctx,True))
        Q.CGContextTranslateCTM(ctx,0,H)
        Q.CGContextScaleCTM(ctx,1,-1)
        paint(state,1.25 if kind=="wait" else 109,0,(part,data.get("bar",0)),True)
    finally:A.NSGraphicsContext.restoreGraphicsState()
    if not rep.representationUsingType_properties_(A.NSBitmapImageFileTypePNG,{}).writeToFile_atomically_(str(path),True):
        raise OSError(path)


if __name__=="__main__":
    import sys
    preview(*sys.argv[1:])

