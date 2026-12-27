"""Shape-specific search spaces for SM87 INT8 kernels (Anima and MOSS)."""
from dataclasses import dataclass

CASES = {
    'anima': (3952, 2048, 2048, 256),
    'moss': (2688, 3072, 9216, 256),
}


@dataclass(frozen=True)
class Spec:
    tm: int
    tn: int
    rm: int
    rn: int
    stages: int
    group: int
    pack: int = 0
    wb: int = 0
    fixed: bool = True

    @property
    def bm(self):
        return self.tm * self.rm

    @property
    def bn(self):
        return self.tn * self.rn

    @property
    def nt(self):
        return self.rm * self.rn * 32

    def options(self, k, ref=False):
        val = dict(TM=self.tm, TN=self.tn, RM=self.rm, RN=self.rn, STAGES=self.stages, GROUP_M=self.group)
        if not ref:
            val.update(PACK_B=self.pack, WB=self.wb, FIX_K=k if self.fixed else 0)
        return tuple(f'-D{name}={v}' for name, v in val.items())


SPECS = {
    'ref': Spec(64, 64, 2, 2, 3, 8, fixed=False),
    'ref8': Spec(64, 32, 2, 4, 3, 8, fixed=False),
    'ref64': Spec(32, 32, 2, 2, 3, 8, fixed=False),
    'a': Spec(64, 64, 2, 2, 3, 8),
    'aw': Spec(64, 64, 2, 2, 3, 8, wb=1),
    'ap': Spec(64, 64, 2, 2, 3, 8, pack=1),
    'apw': Spec(64, 64, 2, 2, 3, 8, pack=1, wb=1),
    'a4': Spec(64, 64, 2, 2, 3, 4),
    'b': Spec(64, 32, 2, 4, 3, 8),
    'bw': Spec(64, 32, 2, 4, 3, 8, wb=1),
    'bp': Spec(64, 32, 2, 4, 3, 8, pack=1),
    'bpw': Spec(64, 32, 2, 4, 3, 8, pack=1, wb=1),
    'b4': Spec(64, 32, 2, 4, 3, 4),
    'bt': Spec(32, 64, 4, 2, 3, 8),
    'c': Spec(32, 64, 2, 2, 3, 4),
    'cw': Spec(32, 64, 2, 2, 3, 4, wb=1),
    'cp': Spec(32, 64, 2, 2, 3, 4, pack=1),
    'c2': Spec(32, 64, 2, 2, 2, 4),
    'd': Spec(32, 32, 2, 2, 3, 4),
    'dp': Spec(32, 32, 2, 2, 3, 4, pack=1),
    'dw': Spec(32, 32, 2, 2, 3, 4, wb=1),
    'e': Spec(64, 32, 2, 2, 3, 8),
    'e2': Spec(64, 32, 2, 2, 2, 8),
    'ep': Spec(64, 32, 2, 2, 3, 8, pack=1),
    'f': Spec(32, 64, 1, 2, 3, 2),
    'fp': Spec(32, 64, 1, 2, 3, 2, pack=1),
    'g': Spec(32, 32, 1, 2, 3, 2),
}

MENU = {
    'anima': 'ref ref8 b a bp ap bw aw bpw apw b4 a4 bt e ep'.split(),
    'moss': 'ref ref8 a b ap bp aw bw apw bpw a4 b4 bt c cp'.split(),
}


def unrolls(k, g):
    width = 4 if g == 64 else 8
    return [u for u in ((1, 2, 4, 8) if g == 64 else (1, 2, 4)) if k % (32 * width * u) == 0 and k // (width * u) <= 512]


def baseline_id(n):
    if n % 64:
        raise ValueError('N must be a multiple of 64 for tc87')
    return 'ref' if n % 128 == 0 else 'ref64'


def check_spec(spec):
    assert (spec.bm + spec.bn) * 64 * spec.stages <= 49152
    assert spec.bm * 4 % spec.nt == spec.bn * 4 % spec.nt == 0
    assert spec.bn % 32 == 0 and 32 <= spec.nt <= 1024


for sp in SPECS.values():
    check_spec(sp)
for name, (_, k, n, g) in CASES.items():
    assert unrolls(k, g) and all(n % SPECS[key].bn == 0 for key in MENU[name])
