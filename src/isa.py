"""
isa.py — Subconjunto curado da ISA RISC-V RV32IMC (extensão C/RVC) usado como
espaço de ações do agente de RL.

Cada ação carrega:
  - name:  mnemônico legível
  - word:  instrução de 16 bits (RVC)  -> encode dá os bytes little-endian
  - op/dst/src/imm: descrição estruturada (FONTE ÚNICA da semântica), usada
    tanto pelo interpretador escalar (apply) quanto pelo vetorizado (verify.py)

As codificações são construídas campo a campo a partir da especificação RVC e
VALIDADAS contra o desmontador capstone e o emulador Unicorn em
scripts/check_encodings.py.

Registradores RVC "primos" (campos de 3 bits) só alcançam x8..x15:
  x8=s0 x9=s1 x10=a0 x11=a1 x12=a2 x13=a3 x14=a4 x15=a5
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List

MASK32 = 0xFFFFFFFF

REG = {"zero": 0, "ra": 1, "sp": 2, "s0": 8, "s1": 9,
       "a0": 10, "a1": 11, "a2": 12, "a3": 13, "a4": 14, "a5": 15}
RVC_PRIME = {r: n - 8 for r, n in REG.items() if 8 <= n <= 15}


def to_signed(v: int) -> int:
    v &= MASK32
    return v - (1 << 32) if v & 0x80000000 else v


def _le16(x: int) -> bytes:
    return bytes([x & 0xFF, (x >> 8) & 0xFF])


# ---- Codificadores RVC (inteiro de 16 bits) -------------------------------
def enc_c_mv(rd, rs2):  return 0x8002 | (rd << 7) | (rs2 << 2)
def enc_c_add(rd, rs2): return 0x9002 | (rd << 7) | (rs2 << 2)

def _ca(funct2, rdp, rs2p):  # CA: C.AND/OR/XOR/SUB
    return (0b100 << 13) | (0b011 << 10) | (rdp << 7) | (funct2 << 5) | (rs2p << 2) | 0b01
def enc_c_sub(rdp, rs2p): return _ca(0b00, rdp, rs2p)
def enc_c_xor(rdp, rs2p): return _ca(0b01, rdp, rs2p)
def enc_c_or (rdp, rs2p): return _ca(0b10, rdp, rs2p)
def enc_c_and(rdp, rs2p): return _ca(0b11, rdp, rs2p)

def _ci(funct3, op, rd, imm6):  # CI: C.LI/ADDI/SLLI
    imm6 &= 0x3F
    return (funct3 << 13) | (((imm6 >> 5) & 1) << 12) | (rd << 7) | ((imm6 & 0x1F) << 2) | op
def enc_c_li(rd, imm):   return _ci(0b010, 0b01, rd, imm)
def enc_c_addi(rd, imm): return _ci(0b000, 0b01, rd, imm)
def enc_c_slli(rd, sh):  return _ci(0b000, 0b10, rd, sh)

def _cb_shift(funct2, rdp, v):  # C.SRLI/SRAI/ANDI
    v &= 0x3F
    return (0b100 << 13) | (((v >> 5) & 1) << 12) | (funct2 << 10) | (rdp << 7) | ((v & 0x1F) << 2) | 0b01
def enc_c_srli(rdp, sh):  return _cb_shift(0b00, rdp, sh)
def enc_c_srai(rdp, sh):  return _cb_shift(0b01, rdp, sh)
def enc_c_andi(rdp, imm): return _cb_shift(0b10, rdp, imm)


@dataclass(frozen=True)
class Action:
    name: str
    word: int
    op: str            # 'mv','add','sub','and','or','xor','srai','srli','slli','li','addi','andi'
    dst: int           # registrador destino
    src: int = -1      # registrador fonte (ou -1)
    imm: int = 0       # imediato / shamt
    size: int = 2

    @property
    def encode(self) -> bytes:
        return _le16(self.word)

    def apply(self, r: Dict[int, int]) -> None:
        op, d, s, im = self.op, self.dst, self.src, self.imm
        if op == "mv":     r[d] = r[s] & MASK32
        elif op == "add":  r[d] = (r[d] + r[s]) & MASK32
        elif op == "sub":  r[d] = (r[d] - r[s]) & MASK32
        elif op == "and":  r[d] = r[d] & r[s]
        elif op == "or":   r[d] = r[d] | r[s]
        elif op == "xor":  r[d] = r[d] ^ r[s]
        elif op == "srai": r[d] = (to_signed(r[d]) >> im) & MASK32
        elif op == "srli": r[d] = (r[d] & MASK32) >> im
        elif op == "slli": r[d] = (r[d] << im) & MASK32
        elif op == "li":   r[d] = im & MASK32
        elif op == "addi": r[d] = (r[d] + im) & MASK32
        elif op == "andi": r[d] = r[d] & (im & MASK32)
        else: raise ValueError(op)
        r[0] = 0


def build_action_set() -> List[Action]:
    """Expressivo o bastante para a solução provavelmente correta de 8 bytes e
    para soluções menores dependentes de condição inicial. Registradores de
    trabalho: a0 (entrada/saída), a1, a2 (auxiliares)."""
    A: List[Action] = []
    work = [("a0", REG["a0"]), ("a1", REG["a1"]), ("a2", REG["a2"])]

    for rd in work:
        for rs2 in work:
            if rd[1] == rs2[1]:
                continue
            rp, sp = RVC_PRIME[rd[0]], RVC_PRIME[rs2[0]]
            A += [
                Action(f"c.mv {rd[0]},{rs2[0]}",  enc_c_mv(rd[1], rs2[1]), "mv",  rd[1], rs2[1]),
                Action(f"c.sub {rd[0]},{rs2[0]}", enc_c_sub(rp, sp),       "sub", rd[1], rs2[1]),
                Action(f"c.and {rd[0]},{rs2[0]}", enc_c_and(rp, sp),       "and", rd[1], rs2[1]),
                Action(f"c.or {rd[0]},{rs2[0]}",  enc_c_or(rp, sp),        "or",  rd[1], rs2[1]),
                Action(f"c.xor {rd[0]},{rs2[0]}", enc_c_xor(rp, sp),       "xor", rd[1], rs2[1]),
            ]
    for rd in work:
        rp = RVC_PRIME[rd[0]]
        for sh in (31, 1):
            A += [
                Action(f"c.srai {rd[0]},{sh}", enc_c_srai(rp, sh), "srai", rd[1], imm=sh),
                Action(f"c.srli {rd[0]},{sh}", enc_c_srli(rp, sh), "srli", rd[1], imm=sh),
                Action(f"c.slli {rd[0]},{sh}", enc_c_slli(rd[1], sh), "slli", rd[1], imm=sh),
            ]
    for rd in work:
        for imm in (0, 1, -1):
            A.append(Action(f"c.li {rd[0]},{imm}", enc_c_li(rd[1], imm), "li", rd[1], imm=imm))

    seen, uniq = set(), []
    for a in A:
        if a.name not in seen:
            seen.add(a.name); uniq.append(a)
    return uniq


ACTIONS: List[Action] = build_action_set()
NAME2ACTION = {a.name: a for a in ACTIONS}


def run_semantic(prog: List[Action], a0: int, a1: int = 0, a2: int = 0) -> int:
    regs = {n: 0 for n in range(32)}
    regs[REG["a0"]] = a0 & MASK32
    regs[REG["a1"]] = a1 & MASK32
    regs[REG["a2"]] = a2 & MASK32
    for ins in prog:
        ins.apply(regs)
    return regs[REG["a0"]] & MASK32


# Referência: ReLU branchless provavelmente correto (8 bytes)
RELU8 = [NAME2ACTION["c.mv a1,a0"], NAME2ACTION["c.srai a1,31"],
         NAME2ACTION["c.and a1,a0"], NAME2ACTION["c.sub a0,a1"]]

# Subconjunto CURADO (16 instruções) usado como espaço de ações do agente PPO.
# Contém as instruções suficientes para construir as 24 soluções ótimas de
# 8 bytes (mais algumas para exploração). A busca exaustiva (oráculo) usa o
# conjunto completo (ACTIONS) para PROVAR otimalidade; o agente trabalha neste
# subconjunto menor, tornando a descoberta por RL viável.
CURATED_NAMES = [
    "c.mv a1,a0", "c.mv a0,a1", "c.mv a2,a0", "c.mv a0,a2",
    "c.srai a0,31", "c.srai a1,31", "c.srai a2,31",
    "c.and a0,a1", "c.and a1,a0", "c.and a0,a2",
    "c.or a0,a1", "c.or a1,a0",
    "c.xor a0,a1", "c.xor a1,a0",
    "c.sub a0,a1", "c.sub a1,a0",
]
CURATED = [NAME2ACTION[n] for n in CURATED_NAMES]


if __name__ == "__main__":
    print(f"Conjunto de ações: {len(ACTIONS)} instruções")
    print("RELU8:", " ; ".join(p.name for p in RELU8),
          "| bytes:", b"".join(p.encode for p in RELU8).hex())
    bad = 0
    tests = list(range(-1000, 1001)) + [-(1 << 31), (1 << 31) - 1, -1, 0, 1, 1 << 30, -(1 << 30)]
    for x in tests:
        if to_signed(run_semantic(RELU8, x)) != max(x, 0):
            bad += 1
    print("amostras:", len(tests), "| falhas:", bad)
    assert bad == 0
    print("OK")
