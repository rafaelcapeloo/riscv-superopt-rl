"""
emulator.py — Wrapper fino sobre o Unicorn Engine para executar bytes RV32IMC
e ler o resultado em a0. Usado tanto pelo ambiente de RL quanto pela
verificação de corretude.
"""
from __future__ import annotations
from unicorn import Uc, UC_ARCH_RISCV, UC_MODE_RISCV32
from unicorn.riscv_const import (
    UC_RISCV_REG_A0, UC_RISCV_REG_A1, UC_RISCV_REG_A2, UC_RISCV_REG_A3,
    UC_RISCV_REG_A4, UC_RISCV_REG_A5,
)

CODE_BASE = 0x10000
CODE_SIZE = 0x1000
MASK32 = 0xFFFFFFFF
_WORK_REGS = (UC_RISCV_REG_A0, UC_RISCV_REG_A1, UC_RISCV_REG_A2,
              UC_RISCV_REG_A3, UC_RISCV_REG_A4, UC_RISCV_REG_A5)


class Emulator:
    def __init__(self):
        self.uc = Uc(UC_ARCH_RISCV, UC_MODE_RISCV32)
        self.uc.mem_map(CODE_BASE, CODE_SIZE)

    def run(self, code: bytes, a0: int, a1: int = 0, a2: int = 0,
            max_instr: int = 64) -> int:
        """Executa `code` com a0/a1/a2 dados; retorna a0 final (uint32).
        Levanta unicorn.UcError em instrução inválida/fault."""
        uc = self.uc
        # zera regs de trabalho para determinismo entre execuções
        for r in _WORK_REGS:
            uc.reg_write(r, 0)
        uc.reg_write(UC_RISCV_REG_A0, a0 & MASK32)
        uc.reg_write(UC_RISCV_REG_A1, a1 & MASK32)
        uc.reg_write(UC_RISCV_REG_A2, a2 & MASK32)
        uc.mem_write(CODE_BASE, code + b"\x00" * 8)
        uc.emu_start(CODE_BASE, CODE_BASE + len(code), count=max_instr)
        return uc.reg_read(UC_RISCV_REG_A0) & MASK32
