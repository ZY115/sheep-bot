"""Positive video evidence of a disappearing set and the remaining physical slots."""
import cv2
import numpy as np


def _tail(img, rail, count, color):
    """Read identical regions, relative to actual measured slot centres."""
    top, pitch = rail
    if not 48 <= pitch <= img.shape[1] / 7:
        return None
    mid = round(top + .63*pitch)
    w, h = round(.35*pitch), round(.33*pitch)
    low, high = (tuple(c+v for c in color) for v in (-17,17))
    masks = []
    for i in range(count,7):
        center = round(img.shape[1]/2+(i-3)*pitch)
        floor = img[mid+round(.37*pitch):mid+round(.44*pitch), center-w:center+w]
        patch = img[mid-h:mid+h,center-w:center+w]
        if not floor.size or patch.shape[:2] != (2*h,2*w):
            return None
        # A moving face may expose a wedge of wood at one side. Require an
        # unbroken base strip as well as wood throughout each quadrant.
        band = cv2.inRange(floor,low,high)
        mask = cv2.inRange(patch,low,high)
        if cv2.countNonZero(band)<.99*band.size:
            return None
        if i>=count+3:
            if cv2.countNonZero(mask)<.999*mask.size:
                return None
            continue
        if not .29*mask.size <= cv2.countNonZero(mask) <= .85*mask.size:
            return None
        # Shrinking rectangles expose a border while the whole face is
        # still visible in the middle. Require the centre to open as well.
        r = round(.085*pitch)
        core = mask[h-r:h+r,w-r:w+r]
        if cv2.countNonZero(core)<.45*core.size:
            return None
        if any(cv2.countNonZero(mask[y:y+h,x:x+w]) < .10*w*h
               for y in (0,h) for x in (0,w)):
            return None
        # All three slots must have the same moving pattern. Differences
        # of a pixel from the subpixel pitch are common on the stream.
        if masks and cv2.countNonZero(cv2.absdiff(masks[0],mask)) > .115*mask.size:
            return None
        masks.append(mask)
    return masks


def tail_breakup(old, img, rail, count, color):
    """Two post-landing frames. Never recognize a card or estimate an expiry here."""
    if count not in (3,4) or old.shape != img.shape:
        return False
    a = _tail(old,rail,count,color)
    b = a and _tail(img,rail,count,color)
    return bool(b and all(cv2.countNonZero(cv2.absdiff(u,v)) > .03*u.size
                          for u,v in zip(a,b)))


def _read_icon(crop, templates):
    """Independent foreground identification. The predicted slot is not an input."""
    if len(templates)<3 or crop.shape != templates.shape[1:]:
        return None
    # Avoid giving credit for matching the blank ivory surface. Require
    # support in both directions (reference ink and actually visible ink).
    ink = (templates[...,0]<180) | (templates[...,1]<172) | (templates[...,2]<105)
    visible = (crop[...,0]<180) | (crop[...,1]<172) | (crop[...,2]<105)
    if np.count_nonzero(visible)<100:
        return None
    diff = np.abs(templates-crop)
    close = (diff[...,0]<=35) & (diff[...,1]<=35) & (diff[...,2]<=35)
    support = (ink & close).sum(axis=(1,2))/np.maximum(1,ink.sum(axis=(1,2)))
    precision = (visible & close).sum(axis=(1,2))/visible.sum()
    votes = (support+precision)*.5
    best = int(votes.argmax())
    if (support[best]<.45 or precision[best]<.40 or close[best].mean()<.45
            or votes[best]-np.partition(votes,-2)[-2]<.25):
        return None
    matched = ink[best] & close[best] & visible
    # A narrow strip or one coloured corner cannot identify a tile.
    if np.count_nonzero(matched)<75 or any(np.count_nonzero(block)<12 for block in
            (matched[:13],matched[13:],matched[:,:14],matched[:,14:])):
        return None
    return best


def shifted_row(img, eye, row, start, color):
    """After a complete observed set, read every survivor at its new centre.

    Return a separate row. Never mutate a detection, use an expected label
    to resolve ambiguity, or use particle-covered pixels for learning.
    """
    from dataclasses import replace
    from vision import CORE
    top, pitch = eye.rail
    count = len(row)
    if (count not in (3,4) or not 0<=start<count or not 48<=pitch<=img.shape[1]/7
            or not any(f.kind==-1 for f in row)):
        return None
    for i,f in enumerate(row):
        x,y = f.center
        if (abs(x-img.shape[1]/2-(i-3)*pitch)>.045*pitch or abs(y-top-.63*pitch)>.05*pitch
                or f.fit<2.40 or not .89*pitch<=f.w<=.98*pitch
                or not .89*pitch<=f.h<=1.01*pitch
                or (f.kind>=0 and not f.sure) or (f.kind<0 and not start<=i<start+3)):
            return None
    # Only the former triple may still show moving fragments. Require
    # positive wood both inside and below, and a bare surface elsewhere.
    low, high = (tuple(c+v for c in color) for v in (-17,17))
    for i in range(count,7):
        x = round(img.shape[1]/2+(i-3)*pitch)
        w = round(.35*pitch)
        floor = img[round(top+pitch):round(top+1.07*pitch),x-w:x+w]
        patch = img[round(top+.30*pitch):round(top+.96*pitch),x-w:x+w]
        if not floor.size or not patch.size:
            return None
        base = cv2.inRange(floor,low,high)
        mask = cv2.inRange(patch,low,high)
        if (cv2.countNonZero(base)<(.34 if i<start+3 else .99)*base.size
                or cv2.countNonZero(mask)<(.48 if i<start+3 else .999)*mask.size):
            return None
    album = eye.album
    bank = np.asarray([t[CORE] for t in album.kinds],dtype=np.int16)
    out = []
    for i,f in enumerate(row):
        if f.kind>=0:
            out.append(f)
            continue
        crop = album.crop(img,f,eye.grid)[CORE].astype(np.int16)
        kind = _read_icon(crop,bank)
        if kind is None or not album.whole[kind] or album.count[kind]<3:
            return None
        out.append(replace(f,kind=kind,sure=True))
    return out


def synchronous_fragments(old,img,rail,start):
    """The same moving debris must cross all three previous slots simultaneously."""
    top, pitch = rail
    w = round(.38*pitch)
    y = round(top+.63*pitch)
    patterns = []
    for i in range(start,start+3):
        x = round(img.shape[1]/2+(i-3)*pitch)
        area = np.s_[y-w:y+w,x-w:x+w]
        if old[area].shape != (w*2,w*2,3) or img[area].shape != old[area].shape:
            return False
        delta = cv2.absdiff(old[area],img[area])
        patterns.append(cv2.inRange(delta,(0,0,0),(42,42,42))==0)
    common = np.logical_and.reduce(patterns).mean()
    return bool(.055<=common<=.40 and common>=.42*max(p.mean() for p in patterns))

def moving_only(previous, current, taken, rail):
    """Are the off-grid sprites moving away from known, accepted sources?

    Only used on clean, item-free boards with an empty reserve. The two
    observations must be consecutive, distinct reads from the same stream.
    No crop from a moving tile becomes a selectable card or a template.
    """
    t0, s0, k0, a, first = previous
    t1, s1, k1, b, second = current
    if (s0 is None or s1 is not s0 or not 0 < k0 < k1 or not 0 < t1-t0 <= .35
            or a.shape != b.shape or not taken or not rail):
        return False
    top, pitch = rail
    if not 48 <= pitch <= b.shape[1]/7:
        return False
    # If one sprite of a kind is visible in both frames it must descend.
    # Different identities or several simultaneous copies can enter/leave
    # the detection band between frames; never pair them by list position.
    for k in {f.kind for f in first.loose} & {f.kind for f in second.loose}:
        left = [f for f in first.loose if f.kind == k]
        right = [f for f in second.loose if f.kind == k]
        if len(left) == len(right) == 1 and right[0].y-left[0].y < .04*pitch:
            return False
    for now, other in ((first,second),(second,first)):
        available = list(taken)
        # Match the highest sprite first so it cannot borrow a lower source.
        for o in sorted(now.loose,key=lambda f:f.y):
            if (not o.sure or o.kind<0 or o.fit < 2.55 or not .70*pitch <= o.w <= 1.15*pitch
                    or not .70*pitch <= o.h <= 1.2*pitch or o.y > top+.45*pitch):
                return False
            candidates = [(f.y,i) for i,f in enumerate(available)
                          if f.sure and f.kind == o.kind and o.y-f.y > .08*pitch]
            if not candidates:
                return False
            available.pop(max(candidates)[1])
            # A stationary reserve, unknown icon or duplicate is never motion.
            if any(abs(t.x-o.x)+abs(t.y-o.y)<.08*pitch for t in (*other.loose,*other.faces)):
                return False
            box = np.s_[round(o.y+.12*o.h):round(o.y+.88*o.h),
                        round(o.x+.12*o.w):round(o.x+.88*o.w)]
            if not a[box].size:
                return False
            delta = cv2.absdiff(a[box], b[box])
            if cv2.countNonZero(cv2.inRange(delta,(0,0,0),(32,32,32))) >= .95*delta.size/3:
                return False
    return True


def empty_tray_badge(img, rail):
    """Recognize only the black/yellow full-clear banner inside the tray."""
    h,w = img.shape[:2]
    top,pitch = rail
    if not 48 <= pitch <= w/7 or not .70*h <= top <= .86*h:
        return False
    patch = img[round(top-.37*pitch):round(top+1.24*pitch),
                round(w/2-2*pitch):round(w/2+2*pitch)]
    if patch.size==0:
        return False
    r,g,b = cv2.split(patch)
    yellow = (r>210)&(g>145)&(b<106)
    return bool(.12 <= (patch.max(2)<68).mean() <= .30 and .21 <= yellow.mean() <= .48
                and all(part.mean()>.10 for part in np.array_split(yellow,3,axis=1)))
