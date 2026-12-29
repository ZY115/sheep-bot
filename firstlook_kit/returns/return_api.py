"""Index all one- and two-color returns on the public, projected support graph."""
from array import array
from ctypes import CDLL, POINTER, c_int, c_ubyte
from dataclasses import dataclass

LIMIT=128
STRIDE=64
NO=255


@dataclass
class Table:
    peaks:dict
    sets:int
    pairs:int
    closed:int


def public(s):
    if s.held>=0 or len(s.bar)>6 or not 0<s.kinds<=24 or len(s.out)!=s.kinds:return
    if any(k<0 or k>=s.kinds or s.bar.count(k)>2 for k in s.bar):return
    if any(v<0 or v>12 for v in s.out):return
    if len(s.tiles)+sum(s.out)>LIMIT:return
    rows=[]
    ids=[]
    for i,t in enumerate(s.tiles):
        if not -1<=t.kind<s.kinds or not -30000<=t.x<2000:return
        if not -30000<=t.y<=30000 or not -30000<=t.z<=30000:return
        rows.append((t.kind,int(t.lit),t.x,t.y,t.z))
        ids.append(i)
    for k,n in enumerate(s.out):
        for _ in range(n):
            # Slots in out are independently available. Repeated faces have a single action ID.
            rows.append((k,1,2000+16*len(rows),0,3000))
            ids.append(-1-k)
    if rows:return rows,ids


class Index:
    def __init__(self,dll):
        self.lib=CDLL(str(dll))
        proc=self.proc=self.lib.returns_table
        ptr=POINTER(c_int)
        proc.argtypes=[c_int,c_int,ptr,ptr,POINTER(c_ubyte),ptr]
        proc.restype=c_int
        self.output=(c_ubyte*(LIMIT*STRIDE))()
        self.details=(c_int*3)()

    def query(self,rows,bar,ids):
        n=len(rows)
        assert 0<n<=LIMIT and len(ids)==n and len(bar)<=6
        raw=array('i',(j for row in rows for j in row))
        assert len(raw)==n*5 and raw.itemsize==4
        a=(c_int*len(raw)).from_buffer(raw)
        b=(c_int*6)(*bar)
        status=self.proc(n,len(bar),b,a,self.output,self.details)
        assert status in (0,1)
        if status:return
        result={}
        if self.details[2]:
            encoded=bytes(memoryview(self.output)[:n*STRIDE])
            valid=bytes([NO])*(1<<len(bar))
            for j,i in enumerate(ids):
                if not rows[j][1]:continue
                block=encoded[j*STRIDE:j*STRIDE+len(valid)]
                if block==valid:continue
                vals={mask:peak for mask,peak in enumerate(block)if peak!=NO}
                assert result.setdefault(i,vals)==vals
        return Table(result,*self.details)

    def read(self,s):
        data=public(s)
        if data:return self.query(data[0],s.bar,data[1])
