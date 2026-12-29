"""Public Y after item use. Keep the original threshold and skip the extra Z network."""
from hashlib import sha256
from pathlib import Path
import json
from . import suggest

CONFIG="edf9b7e346e75fad8397f25f8764fac0577d2627d8e6cb804a2a7fed8b2ca988"


class Resume(suggest.Adviser):
    """One tick counter per game, one instance per thread. Never dispatches an action."""
    def __init__(self,library,*,geometry_library=None):
        if not __debug__:raise RuntimeError("normal Python with assertions enabled is required")
        raw=(suggest.HERE/"numeric.json").read_bytes()
        if sha256(raw).hexdigest()!=CONFIG:raise ValueError("unverified price table")
        dll=Path(library).resolve(strict=True)
        self.base=suggest.proposal.Reader(geometry_library or dll,"EachCombo")
        self.name="Resume"
        self.factor=1.
        self.model,self.prices=suggest._parameters(suggest.HERE,json.loads(raw)["y"],"y",dll)
        self.extra,self.reserve=None,()
