"""
measure_baselines.py — Compila ReLU(x) para RV32IMC com clang (e GCC-RISCV, se
disponível) em vários níveis de otimização e mede o TAMANHO REAL do código da
função (em bytes), com e sem a instrução de retorno.

- tamanho total  = tamanho do símbolo `relu` (inclui o `ret`)
- tamanho cálculo = total menos a instrução de retorno final
  (comparável ao código straight-line descoberto pelo agente, que não tem ret)

Usa objcopy (BFD) para extrair a seção da função e capstone para desmontar.
"""
from __future__ import annotations
import json, os, re, shutil, subprocess, sys
from capstone import Cs, CS_ARCH_RISCV, CS_MODE_RISCV32, CS_MODE_RISCVC

HERE = os.path.dirname(__file__)
SRC = os.path.join(HERE, "relu.c")
ENVBIN = "/home/capelo/miniforge3/envs/tcc/bin"
md = Cs(CS_ARCH_RISCV, CS_MODE_RISCV32 | CS_MODE_RISCVC)
RET_MNEMS = {"ret", "c.jr", "jr", "jalr", "c.jalr", "c.ret"}

# (rótulo, compilador, prefixo-binutils, níveis)
TOOLCHAINS = []
if os.path.exists(os.path.join(ENVBIN, "clang")):
    TOOLCHAINS.append(("clang", os.path.join(ENVBIN, "clang"),
                       ["--target=riscv32-unknown-elf"],
                       os.path.join(ENVBIN, "objcopy"),
                       os.path.join(ENVBIN, "readelf"),
                       ["-O0", "-O1", "-O2", "-O3", "-Os", "-Oz"]))
gcc = shutil.which("riscv64-linux-gnu-gcc")
if gcc:
    TOOLCHAINS.append(("gcc", gcc, [],
                       shutil.which("riscv64-linux-gnu-objcopy") or "objcopy",
                       shutil.which("riscv64-linux-gnu-readelf") or "readelf",
                       ["-O0", "-O1", "-O2", "-O3", "-Os"]))


def sym_size(readelf, obj, name="relu"):
    out = subprocess.check_output([readelf, "-sW", obj], text=True)
    for line in out.splitlines():
        if re.search(rf"\b{name}\b", line) and " FUNC " in line:
            cols = line.split()
            # Value Size Type Bind Vis Ndx Name  -> Size é a 3a coluna
            try:
                return int(cols[2], 0)
            except ValueError:
                return int(cols[2])
    return None


def func_bytes(readelf, obj, size=None):
    """Extrai os bytes da função via 'readelf -x <secao>' (BFD genérico lê
    o ELF RISC-V mesmo sem suporte a desmontagem)."""
    for sec in (".text.relu", ".text"):
        try:
            out = subprocess.check_output([readelf, "-x", sec, obj],
                                          text=True, stderr=subprocess.DEVNULL)
        except subprocess.CalledProcessError:
            continue
        hexstr = ""
        for line in out.splitlines():
            m = re.match(r"\s*0x[0-9a-fA-F]+\s+(.*)", line)
            if not m:
                continue
            hexpart = re.split(r"\s{2,}", m.group(1).rstrip())[0]
            for tok in hexpart.split():
                if re.fullmatch(r"[0-9a-fA-F]+", tok):
                    hexstr += tok
        data = bytes.fromhex(hexstr)
        if data:
            return data[:size] if size else data
    return b""


def disasm(code):
    return [(i.size, f"{i.mnemonic} {i.op_str}".strip()) for i in md.disasm(code, 0)]


def main():
    rows = []
    for label, cc, base_flags, objcopy, readelf, levels in TOOLCHAINS:
        for lvl in levels:
            obj = os.path.join(HERE, f"relu_{label}{lvl}.o")
            cmd = [cc] + base_flags + ["-march=rv32imc", "-mabi=ilp32", lvl,
                   "-ffunction-sections", "-ffreestanding", "-nostdlib",
                   "-c", SRC, "-o", obj]
            try:
                subprocess.check_output(cmd, stderr=subprocess.STDOUT)
            except subprocess.CalledProcessError as e:
                print(f"[skip] {label} {lvl}: {e.output.decode()[:200]}")
                continue
            total = sym_size(readelf, obj)
            code = func_bytes(readelf, obj, total)
            ins = disasm(code)
            ret_sz = ins[-1][0] if ins and ins[-1][1].split()[0] in RET_MNEMS else 0
            total_b = total if total is not None else sum(s for s, _ in ins)
            compute_b = total_b - ret_sz
            rows.append({"toolchain": label, "opt": lvl, "total_bytes": total_b,
                         "compute_bytes": compute_b,
                         "asm": " ; ".join(m for _, m in ins)})
            os.remove(obj)
            if os.path.exists(obj + ".text.bin"):
                os.remove(obj + ".text.bin")

    print(f"{'toolchain':9} {'opt':5} {'total':>6} {'compute':>8}  asm")
    print("-" * 90)
    for r in rows:
        print(f"{r['toolchain']:9} {r['opt']:5} {r['total_bytes']:>6} "
              f"{r['compute_bytes']:>8}  {r['asm']}")

    outp = os.path.join(HERE, "..", "results", "baselines.json")
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    with open(outp, "w") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSalvo em results/baselines.json ({len(rows)} linhas)")
    if not rows:
        sys.exit("Nenhum toolchain disponivel.")


if __name__ == "__main__":
    main()
