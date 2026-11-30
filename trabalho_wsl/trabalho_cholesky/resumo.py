#!/usr/bin/env python3
"""Junta os resultados de make teste das duas versoes numa tabela de speedup.

Le cholesky_sequencial/resultados/teste_*.csv e cholesky_cuda/resultados/
teste_*.csv. Para cada (n, matrizes) usa o teste mais recente de cada versao
e a mediana das rodadas. Grava resumo.txt (tabela) e resumo.csv.

    speedup total  = mediana sequencial / mediana CUDA (copias + kernel)
    speedup kernel = mediana sequencial / mediana so do kernel

Com --relatorio, grava tambem relatorio_final.txt: ambiente (CPU, GPU,
compiladores), verificacao, resumo, falhas e a tabela de cada teste.
"""
import csv
import glob
import os
import re
import socket
import subprocess
import sys
import statistics
import time

PASTAS = {"sequencial": "cholesky_sequencial", "cuda": "cholesky_cuda"}
BASE = os.path.dirname(os.path.abspath(__file__))


def carregar(pasta):
    """{(n, matrizes): {coluna: mediana, "txt": caminho}} do teste mais recente
    de cada config. O nome do arquivo termina com data e hora, entao a ordem
    alfabetica dentro da mesma config e a ordem cronologica."""
    res = {}
    for caminho in sorted(glob.glob(os.path.join(pasta, "resultados", "teste_*.csv"))):
        with open(caminho) as f:
            rodadas = list(csv.DictReader(f))
        if not rodadas:
            continue
        chave = (int(rodadas[0]["n"]), int(rodadas[0]["matrizes"]))
        colunas = [c for c in rodadas[0] if c.startswith("tempo")]
        res[chave] = {c: statistics.median(float(r[c]) for r in rodadas) for c in colunas}
        res[chave]["txt"] = caminho[:-4] + ".txt"
    return res


def puladas():
    """{(n, matrizes)} das combinacoes que medicoes.py pulou por falta de memoria."""
    res = set()
    for linha in (ler("falhas.txt") or "").splitlines():
        m = re.match(r"pulada: (\d+) matrizes, n = (\d+):", linha)
        if m:
            res.add((int(m.group(2)), int(m.group(1))))
    return res


def tabela_resumo(seq, gpu):
    cab = ["n", "matrizes", "seq (s)", "cuda total (s)", "h2d (s)", "kernel (s)",
           "d2h (s)", "speedup total", "speedup kernel"]
    linhas = []
    sem_memoria = puladas()
    for n, m in sorted(set(seq) | set(gpu) | sem_memoria):
        s, g = seq.get((n, m), {}), gpu.get((n, m), {})
        if not s and not g:
            linhas.append([n, m, "nao cabe na memoria", "", "", "", "", "", ""])
            continue
        ts, tg, tk = s.get("tempo_s"), g.get("tempo_s"), g.get("tempo_kernel_s")
        fmt = lambda x: f"{x:.6f}" if x is not None else "-"
        razao = lambda a, b: f"{a / b:.1f}x" if a and b else "-"
        linhas.append([n, m, fmt(ts), fmt(tg), fmt(g.get("tempo_h2d_s")), fmt(tk),
                       fmt(g.get("tempo_d2h_s")), razao(ts, tg), razao(ts, tk)])

    larg = [max(len(str(x)) for x in col) for col in zip(cab, *linhas)]
    sep = "+" + "+".join("-" * (w + 2) for w in larg) + "+"
    lin = lambda l: "| " + " | ".join(str(x).rjust(w) for x, w in zip(l, larg)) + " |"
    texto = "\n".join([
        "Resumo: mediana das rodadas de cada configuracao (teste mais recente)",
        "",
        sep, lin(cab), sep, *[lin(l) for l in linhas], sep, "",
        "speedup total  = sequencial / CUDA com as copias de ida e volta",
        "speedup kernel = sequencial / so os kernels da GPU (transposicoes + inversao)",
        "'-' = sem resultado (veja as combinacoes que falharam)",
        "",
    ])
    return cab, linhas, texto


def comando(args):
    try:
        r = subprocess.run(args, capture_output=True, text=True, cwd=BASE)
        return (r.stdout + r.stderr).strip() or "(sem saida)"
    except OSError:
        return "(nao disponivel)"


def ler(nome):
    caminho = os.path.join(BASE, nome)
    if not os.path.exists(caminho):
        return None
    with open(caminho) as f:
        return f.read().strip()


def ambiente():
    cpu = [" ".join(l.split()) for l in comando(["lscpu"]).splitlines()
           if l.startswith(("Model name", "CPU(s):"))]
    mem = [" ".join(l.split()) for l in comando(["free", "-h"]).splitlines() if l.startswith("Mem")]
    gpu = comando(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                   "--format=csv,noheader"])
    return "\n".join([
        f"Maquina : {socket.gethostname()}",
        f"Kernel  : {comando(['uname', '-r'])}",
        *[f"CPU     : {l}" for l in cpu],
        *[f"RAM     : {l}" for l in mem],
        f"GPU     : {gpu}",
        f"gcc     : {comando(['gcc', '--version']).splitlines()[0]}",
        "",
        comando(["make", "-s", "--no-print-directory", "-C", PASTAS["cuda"], "info", "info-gpu"]),
    ])


def secao(titulo, corpo):
    return f"{'=' * 78}\n{titulo}\n{'=' * 78}\n{corpo}\n"


def main():
    seq = carregar(os.path.join(BASE, PASTAS["sequencial"]))
    gpu = carregar(os.path.join(BASE, PASTAS["cuda"]))
    if not seq and not gpu:
        print("Nenhum resultado encontrado: rode make medicoes antes")
        return

    _, linhas, texto = tabela_resumo(seq, gpu)
    with open(os.path.join(BASE, "resumo.txt"), "w") as f:
        f.write(texto)
    with open(os.path.join(BASE, "resumo.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["n", "matrizes", "seq_s", "cuda_total_s", "cuda_h2d_s",
                    "cuda_kernel_s", "cuda_d2h_s", "speedup_total", "speedup_kernel"])
        for l in linhas:
            if l[2] == "nao cabe na memoria":
                w.writerow([l[0], l[1]] + ["nao_cabe"] * 7)
            else:
                w.writerow([x.rstrip("x") if isinstance(x, str) else x for x in l])
    print(texto)

    if "--relatorio" not in sys.argv[1:]:
        return

    detalhes = []
    for nome, res in (("SEQUENCIAL", seq), ("CUDA", gpu)):
        for chave in sorted(res):
            txt = res[chave]["txt"]
            if os.path.exists(txt):
                with open(txt) as f:
                    detalhes.append(f"--- {nome}: {os.path.relpath(txt, BASE)}\n{f.read().strip()}\n")

    partes = [
        "RELATORIO FINAL: inversao em lote por Cholesky, sequencial x CUDA\n"
        f"Gerado em {time.strftime('%Y-%m-%d %H:%M:%S')}\n",
        secao("AMBIENTE", ambiente()),
        secao("VERIFICACAO (mesmo lote nas duas versoes)",
              ler("verificacao.txt") or "(nao rodou: use make verificar)"),
        secao("RESUMO", texto.strip()),
        secao("COMBINACOES PULADAS OU QUE FALHARAM", ler("falhas.txt") or "(nenhuma)"),
        secao("DETALHES DE CADA TESTE", "\n".join(detalhes)),
    ]
    with open(os.path.join(BASE, "relatorio_final.txt"), "w") as f:
        f.write("\n".join(partes))
    print(os.path.join(BASE, "relatorio_final.txt"))


if __name__ == "__main__":
    main()
