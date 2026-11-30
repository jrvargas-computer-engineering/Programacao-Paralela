#!/usr/bin/env python3
"""Roda o teste de inversao varias vezes e grava os resultados (txt + csv).

Uso:
    python3 rodar_testes.py <rodadas> <matrizes> <n>
                            [--aquecimento K] [--nucleo C] [--programa <executavel>]

Compila (make), gera uma entrada com <matrizes> matrizes <n>x<n> (semente fixa),
roda K rodadas de aquecimento (descartadas) e depois <rodadas> rodadas medidas
sobre a mesma entrada, apaga a entrada e grava em resultados/ (na pasta do
programa medido):
    teste_n<n>_m<matrizes>_<data>_<hora>.txt  tabela ASCII e estatisticas
    teste_n<n>_m<matrizes>_<data>_<hora>.csv  uma linha por rodada medida

Colunas do CSV do programa: versao,n,matrizes,tempo_s,erro_max e, depois de
tempo_s, quaisquer colunas numericas extras (ex.: tempos da GPU), que entram
na tabela e nas estatisticas sem mudar este script.

Se uma rodada falhar, o teste para; a mensagem esta em logs/.
"""
import argparse
import csv
import os
import platform
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time

DIR_DADOS = "dados"
DIR_RESULTADOS = "resultados"
SEMENTE = 0
FIXAS = ("versao", "n", "matrizes", "tempo_s", "erro_max")
LOTE_CURTO_S = 0.010  # abaixo disso a medida e dominada por ruido


def ler_arquivo(caminho, padrao="desconhecido"):
    try:
        with open(caminho) as f:
            return f.read().strip()
    except OSError:
        return padrao


def modelo_cpu():
    for linha in ler_arquivo("/proc/cpuinfo", "").splitlines():
        if linha.startswith("model name"):
            return linha.split(":", 1)[1].strip()
    return "desconhecido"


def compilador(pasta):
    """Comando de compilacao e versao do compilador, lidos do alvo `compilador`
    do Makefile da pasta do programa medido."""
    r = subprocess.run(["make", "-s", "--no-print-directory", "-C", pasta, "compilador"],
                       capture_output=True, text=True)
    linhas = r.stdout.strip().splitlines()
    if r.returncode != 0 or len(linhas) < 2:
        return "desconhecido", "desconhecido"
    return linhas[0], linhas[1]


def gpu():
    """Nome das GPUs NVIDIA, se o nvidia-smi existir (vazio na versao CPU)."""
    if shutil.which("nvidia-smi") is None:
        return ""
    r = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                       capture_output=True, text=True)
    nomes = [l.strip() for l in r.stdout.splitlines() if l.strip()]
    if r.returncode != 0 or not nomes:
        return ""
    visiveis = os.environ.get("CUDA_VISIBLE_DEVICES")
    extra = f" (CUDA_VISIBLE_DEVICES={visiveis})" if visiveis else ""
    return ", ".join(nomes) + extra


def carga():
    try:
        return "%.2f %.2f %.2f" % os.getloadavg()
    except OSError:
        return "desconhecida"


def tabela(cabecalho, linhas, rodape):
    """Tabela ASCII; colunas alinhadas a direita, rodape separado por uma linha."""
    larg = [max(len(str(x)) for x in col) for col in zip(cabecalho, *linhas, *rodape)]
    sep = "+" + "+".join("-" * (w + 2) for w in larg) + "+"
    fmt = lambda lin: "| " + " | ".join(str(x).rjust(w) for x, w in zip(lin, larg)) + " |"
    saida = [sep, fmt(cabecalho), sep]
    saida += [fmt(lin) for lin in linhas]
    saida += [sep] + [fmt(lin) for lin in rodape] + [sep]
    return "\n".join(saida)


def rodar(programa, entrada, csv_saida, quantas, rotulo):
    for r in range(1, quantas + 1):
        if subprocess.run([programa, entrada, csv_saida]).returncode != 0:
            sys.exit(f"Erro na rodada {r} ({rotulo}): veja o log mais recente em logs/")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("rodadas", type=int, help="numero de rodadas medidas")
    p.add_argument("matrizes", type=int, help="numero de matrizes do lote")
    p.add_argument("n", type=int, help="dimensao das matrizes")
    p.add_argument("--aquecimento", type=int, default=1,
                   help="rodadas descartadas antes das medidas (padrao 1)")
    p.add_argument("--nucleo", type=int,
                   help="fixa as rodadas neste nucleo (padrao: o sistema escolhe)")
    p.add_argument("--programa",
                   help="executavel a medir (padrao: ./cholesky da pasta do script)")
    args = p.parse_args()
    if args.rodadas < 1 or args.matrizes < 1 or args.n < 1 or args.aquecimento < 0:
        sys.exit("Erro: rodadas, matrizes e n precisam ser >= 1 e aquecimento >= 0")

    # Um --programa relativo e relativo a pasta de onde o usuario chamou; o
    # resto (dados/, logs/, gerar_matrizes) e relativo a pasta do script
    pasta_script = os.path.dirname(os.path.abspath(__file__))
    programa = os.path.abspath(args.programa) if args.programa else \
        os.path.join(pasta_script, "cholesky")
    pasta_programa = os.path.dirname(programa)
    os.chdir(pasta_script)

    # Recompila se preciso, com o Makefile da pasta do programa: o txt registra
    # as flags desse Makefile, entao o binario medido tem que ter saido dele
    if subprocess.run(["make", "-s", "--no-print-directory", "-C", pasta_programa]).returncode != 0:
        sys.exit("Erro: a compilacao falhou")
    if subprocess.run(["make", "-s", "--no-print-directory", "gerar_matrizes"]).returncode != 0:
        sys.exit("Erro: a compilacao do gerador de matrizes falhou")

    # Antes do gerador, que tambem ocupa a CPU e subiria a carga medida
    carga_antes = carga()

    inicio = time.localtime()
    carimbo = time.strftime("%Y-%m-%d_%H-%M-%S", inicio)
    entrada = os.path.join(DIR_DADOS, f"matrizes_n{args.n}_{args.matrizes}.bin")
    if subprocess.run(["./gerar_matrizes", "-o", DIR_DADOS,
                       "-n", str(args.n), "--count", str(args.matrizes),
                       "--seed", str(SEMENTE)],
                      stdout=subprocess.DEVNULL).returncode != 0:
        if os.path.exists(entrada):
            os.remove(entrada)
        sys.exit("Erro: o gerador de matrizes falhou")

    if args.nucleo is not None:
        try:
            os.sched_setaffinity(0, {args.nucleo})  # os filhos herdam
        except (OSError, ValueError) as e:
            os.remove(entrada)
            sys.exit(f"Erro: nao foi possivel fixar no nucleo {args.nucleo}: {e}")

    with tempfile.TemporaryDirectory() as tmp:
        csv_aquec = os.path.join(tmp, "aquecimento.csv")
        csv_tmp = os.path.join(tmp, "rodadas.csv")
        try:
            rodar(programa, entrada, csv_aquec, args.aquecimento, "aquecimento")
            rodar(programa, entrada, csv_tmp, args.rodadas, "medida")
        finally:
            os.remove(entrada)
        with open(csv_tmp) as f:
            leitor = csv.DictReader(f)
            colunas = leitor.fieldnames
            rodadas = list(leitor)
    carga_depois = carga()

    extras = [c for c in colunas if c not in FIXAS]
    medidas = ["tempo_s"] + extras
    valores = {c: [float(r[c]) for r in rodadas] for c in medidas}
    tempos = valores["tempo_s"]
    erro_max = max(float(r["erro_max"]) for r in rodadas)
    comando_cc, versao_cc = compilador(pasta_programa)
    nome_gpu = gpu()

    por_matriz = lambda t: f"{t / args.matrizes * 1e6:.3f}"
    cab = ["Rodada", "Tempo (s)", "Por matriz (us)"] + [f"{c}" for c in extras] + ["erro_max"]
    linhas = [[i, f"{tempos[i - 1]:.6f}", por_matriz(tempos[i - 1])]
              + [f"{valores[c][i - 1]:.6f}" for c in extras] + [r["erro_max"]]
              for i, r in enumerate(rodadas, 1)]
    funcoes = [("Media", statistics.mean), ("Mediana", statistics.median),
               ("Minimo", min), ("Maximo", max)]
    if len(tempos) > 1:
        funcoes.append(("Desvio padrao", statistics.stdev))
    rodape = [[nome, f"{f(tempos):.6f}", por_matriz(f(tempos))]
              + [f"{f(valores[c]):.6f}" for c in extras] + [""]
              for nome, f in funcoes]

    mediana = statistics.median(tempos)
    avisos = []
    if mediana < LOTE_CURTO_S:
        avisos.append(f"AVISO: mediana de {mediana * 1e3:.3f} ms, abaixo de "
                      f"{LOTE_CURTO_S * 1e3:.0f} ms; use mais matrizes para uma "
                      "medida confiavel.")

    nucleo = str(args.nucleo) if args.nucleo is not None else "nao fixado"
    governor = ler_arquivo("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    texto = "\n".join([
        "Teste de inversao por Cholesky",
        "",
        f"Data       : {time.strftime('%Y-%m-%d %H:%M:%S', inicio)}",
        f"Versao     : {rodadas[0]['versao']}",
        f"n          : {args.n}",
        f"Matrizes   : {args.matrizes}",
        f"Rodadas    : {args.rodadas} medida(s) + {args.aquecimento} de aquecimento "
        "(descartada(s))",
        f"erro_max   : {erro_max:.4e}  (max |A*A^-1 - I| entre as rodadas medidas)",
        f"Semente    : {SEMENTE}",
        "",
        f"Maquina    : {socket.gethostname()}",
        f"CPU        : {modelo_cpu()} ({os.cpu_count()} nucleos logicos)",
        *([f"GPU        : {nome_gpu}"] if nome_gpu else []),
        f"Kernel     : {platform.system()} {platform.release()}",
        f"Governor   : {governor}",
        f"Nucleo     : {nucleo}",
        f"Carga      : {carga_antes} (antes)  {carga_depois} (depois)  "
        "[media de 1, 5 e 15 min]",
        f"Compilacao : {comando_cc}",
        f"Compilador : {versao_cc}",
        "",
        "Tempo = tempo_s do programa: inversao do lote inteiro (na GPU, inclui as",
        "copias de ida e volta); leitura e verificacao ficam de fora.",
        "Metrica principal: mediana.",
        *avisos,
        "",
        tabela(cab, linhas, rodape),
        "",
    ])

    pasta_resultados = os.path.join(pasta_programa, DIR_RESULTADOS)
    os.makedirs(pasta_resultados, exist_ok=True)
    base = os.path.join(pasta_resultados, f"teste_n{args.n}_m{args.matrizes}_{carimbo}")
    with open(base + ".txt", "w") as f:
        f.write(texto)
    with open(base + ".csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rodada"] + colunas)
        for i, r in enumerate(rodadas, 1):
            w.writerow([i] + [r[c] for c in colunas])
    print(base + ".txt")


if __name__ == "__main__":
    main()
