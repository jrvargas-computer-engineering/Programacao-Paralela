#!/usr/bin/env python3
"""Roda make teste nas duas versoes para cada combinacao (matrizes, n) da
grade e no fim gera o resumo. Usa so a biblioteca padrao.

Uso: python3 medicoes.py --lotes "1000 10000 ..." --dims "8 16 ..."
                         [--rodadas R] [--aquecimento K]

Grade completa: todo n com todo tamanho de lote, para as curvas serem
comparaveis. Uma combinacao que nao cabe na memoria e pulada nas DUAS versoes
(sem processar em pedacos), com o motivo anotado em falhas.txt:
  - GPU: entrada + inversas + area de trabalho de cada thread do grid devem
    caber em FRACAO_GPU da memoria da GPU 0 (a que o programa usa);
  - RAM: entrada + inversas devem caber em FRACAO_RAM da memoria disponivel;
  - disco: o arquivo de entrada precisa caber no disco.
Uma combinacao que falha ao rodar tambem vai para falhas.txt, e as outras
continuam.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys

BASE = os.path.dirname(os.path.abspath(__file__))
SEQ, CUDA = "cholesky_sequencial", "cholesky_cuda"
FRACAO_GPU = 0.85  # folga para o contexto CUDA e o que o sistema usa da GPU
FRACAO_RAM = 0.80
CPLX = 16          # bytes de um complexo double
THREADS_POR_BLOCO = 256


def gpu():
    """(sms, threads_por_sm, memoria_bytes) da GPU 0, ou None sem GPU."""
    r = subprocess.run(["make", "-s", "--no-print-directory", "-C", CUDA, "info-gpu"],
                       cwd=BASE, capture_output=True, text=True)
    m = re.search(r"dados: sms=(\d+) threads_sm=(\d+) memoria=(\d+)", r.stdout)
    return tuple(int(x) for x in m.groups()) if m else None


def ram_disponivel():
    try:
        with open("/proc/meminfo") as f:
            for linha in f:
                if linha.startswith("MemAvailable:"):
                    return int(linha.split()[1]) * 1024
    except OSError:
        pass
    return None


def gb(b):
    return f"{b / 1e9:.1f} GB"


def motivo_para_pular(m, n, info_gpu, ram, disco):
    lote = m * n * n * CPLX
    if info_gpu:
        sms, threads_sm, mem = info_gpu
        # Mesmo calculo do grid de main.cu: blocos que enchem os SMs, limitado
        # ao necessario para o lote; cada thread tem W (n x n) e inv_diag (n)
        blocos = min(sms * (threads_sm // THREADS_POR_BLOCO),
                     -(-m // THREADS_POR_BLOCO))
        trabalho = blocos * THREADS_POR_BLOCO * (n * n * CPLX + n * 8)
        precisa = 2 * lote + trabalho
        if precisa > FRACAO_GPU * mem:
            return (f"nao cabe na GPU: precisa {gb(precisa)}, limite "
                    f"{gb(FRACAO_GPU * mem)} ({FRACAO_GPU:.0%} de {gb(mem)})")
    if ram and 2 * lote > FRACAO_RAM * ram:
        return (f"nao cabe na RAM: precisa {gb(2 * lote)}, limite "
                f"{gb(FRACAO_RAM * ram)} ({FRACAO_RAM:.0%} da RAM disponivel)")
    if lote * 1.1 > disco:
        return f"nao cabe no disco: entrada de {gb(lote)}, livre {gb(disco)}"
    return None


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--lotes", required=True)
    p.add_argument("--dims", required=True)
    p.add_argument("--rodadas", default="5")
    p.add_argument("--aquecimento", default="1")
    args = p.parse_args()
    lotes = [int(x) for x in args.lotes.split()]
    dims = [int(x) for x in args.dims.split()]

    info_gpu = gpu()
    ram = ram_disponivel()
    disco = shutil.disk_usage(os.path.join(BASE, SEQ)).free
    if info_gpu is None:
        print("AVISO: GPU nao encontrada; a versao CUDA vai falhar", file=sys.stderr)

    falhas = []
    for n in dims:
        for m in lotes:
            motivo = motivo_para_pular(m, n, info_gpu, ram, disco)
            if motivo:
                falhas.append(f"pulada: {m} matrizes, n = {n}: {motivo}")
                print(falhas[-1])
                continue
            for versao in (SEQ, CUDA):
                r = subprocess.run(["make", "-s", "--no-print-directory", "-C", versao, "teste",
                                    f"RODADAS={args.rodadas}", f"AQUECIMENTO={args.aquecimento}",
                                    f"MATRIZES={m}", f"N={n}"], cwd=BASE)
                if r.returncode != 0:
                    falhas.append(f"falhou: {versao}, {m} matrizes, n = {n} "
                                  f"(mensagem em {SEQ}/logs/)")
                    print(falhas[-1])

    with open(os.path.join(BASE, "falhas.txt"), "w") as f:
        f.write("\n".join(falhas) + ("\n" if falhas else ""))
    subprocess.run([sys.executable, os.path.join(BASE, "resumo.py")], cwd=BASE)


if __name__ == "__main__":
    main()
