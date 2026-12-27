"""Search tables for TCX SM87/SM89 kernels (MOSS and Anima)."""
from dataclasses import dataclass
import re

MOSS_IMAGE_TOKENS = 48 * 56
MOSS_CASES = ('moss', 'moss_2737')


def partitions(m, stripe):
    if not stripe:
        return (m,)
    count, tail = divmod(m, stripe)
    if m == 2737 and stripe in (896, 384):
        return (stripe,) * (count - 1) + (stripe + tail,)
    return (stripe,) * count + ((tail,) if tail else ())


def qkv_key(key):
    return (
        isinstance(key, str)
        and re.fullmatch(r'(?:(?:model\.)?diffusion_model\.)?layers\.[0-9]+\.proj\.qkv\.weight', key) is not None
    )


def qkv_bucket(m):
    if type(m) is not int or m < MOSS_IMAGE_TOKENS:
        return None
    return 'moss' if m == MOSS_IMAGE_TOKENS else f'moss_{m}'


def qkv_rows(key, shape, n):
    if (
        not qkv_key(key)
        or type(n) is not int
        or n != 9216
        or not isinstance(shape, (list, tuple))
        or len(shape) not in (2, 3)
        or not all(type(d) is int for d in shape)
        or shape[-1] != 3072
    ):
        return None
    if len(shape) == 3 and shape[0] != 1:
        return None
    m = shape[-2]
    return m if qkv_bucket(m) else None


CASES = {
    'moss': (MOSS_IMAGE_TOKENS, 3072, 9216, 256),
    'moss_2737': (MOSS_IMAGE_TOKENS + 49, 3072, 9216, 256),
    'anima': (3952, 2048, 2048, 256),
}
SUITES = {
    'moss': ['moss'],
    'qkv49': ['moss_2737'],
    'anima': ['anima'],
}


@dataclass(frozen=True)
class Tile:
    tm: int
    tn: int
    rm: int
    rn: int
    stages: int
    group: int
    wb: int
    origin: str = 'new'

    @property
    def bn(self):
        return self.tn * self.rn

    @property
    def bm(self):
        return self.tm * self.rm

    @property
    def threads(self):
        return 32 * self.rm * self.rn

    def macros(self, k, dtype):
        d = dict(TM=self.tm, TN=self.tn, RM=self.rm, RN=self.rn, STAGES=self.stages, GROUP_M=self.group)
        if self.origin != 'ref':
            d.update(FIX_K=k, WB=self.wb)
            if self.origin == 'new':
                d.update(BF16=int(dtype == 'bf'))
            else:
                d.update(PACK_B=0)
        return tuple(f'-D{key}={v}' for key, v in d.items())


def variants():
    return dict(
        a=Tile(64, 64, 2, 2, 3, 8, 0),
        aw=Tile(64, 64, 2, 2, 3, 8, 1),
        ar=Tile(64, 64, 2, 2, 3, 8, 2),
        a7=Tile(64, 64, 2, 2, 3, 7, 2),
        b=Tile(64, 32, 2, 4, 3, 8, 0),
        bw=Tile(64, 32, 2, 4, 3, 8, 1),
        br=Tile(64, 32, 2, 4, 3, 8, 2),
        c4=Tile(32, 32, 2, 4, 4, 8, 2),
        narrow=Tile(32, 64, 1, 2, 3, 2, 2),
        small=Tile(32, 32, 2, 2, 3, 4, 0),
    )


TABLE = {
    87: {
        **variants(),
        'ref': Tile(64, 64, 2, 2, 3, 8, 0, 'ref'),
        'ref8': Tile(64, 32, 2, 4, 3, 8, 0, 'ref'),
        'prevbw': Tile(64, 32, 2, 4, 3, 8, 1, 'prev'),
    },
    89: variants(),
}

MENUS = {
    87: {
        'moss': ['q4/ref', 'q4/ref8', 'q4/aw', 'q4/ar', 'q4/a7', 'q4/br', 'q4/c4'],
        'anima': ['q2/ref', 'q2/ref8', 'q2/aw', 'q2/ar', 'q2/br', 'q2/prevbw'],
    },
    89: {
        'moss': ['q4/a', 'q4/aw', 'q4/ar', 'q4/a7', 'q2/br', 'q4/c4', 'q4/bw', 'q4/ar@896', 'q4/a7@384'],
        'anima': ['q2/a', 'q2/aw', 'q2/ar', 'q2/br', 'q2/bw'],
    },
}


def family(case):
    if case in MOSS_CASES:
        return 'moss'
    return 'anima'


def precision(arch, case):
    return 'bf' if arch == 89 and case in MOSS_CASES else 'fp'


def check_case(arch, case, tag):
    if case not in CASES:
        raise ValueError(f'unconfigured case {case!r}')
    if tag in ('ck', 'fp16', 'bf16'):
        if tag != 'ck' and tag != precision(arch, case) + '16':
            raise ValueError('incompatible floating point reference')
        return
    if tag not in MENUS[arch][family(case)]:
        raise ValueError(f'{tag} not configured on sm_{arch} for {case}')
    r, key = tag.split('@')[0].split('/')
    t = TABLE[arch][key]
    _, k, n, g = CASES[case]
    threads, tail = divmod(k, (4 if g == 64 else 8) * int(r[1:]))
    if (
        tail
        or threads % 32
        or not 32 <= threads <= 512
        or n % t.bn
        or t.bm * 4 % t.threads
        or t.bn * 4 % t.threads
        or (t.bm + t.bn) * 64 * t.stages > 49152
    ):
        raise ValueError('invalid launch')


for arch in TABLE:
    for case in CASES:
        for tag in MENUS[arch][family(case)]:
            check_case(arch, case, tag)
