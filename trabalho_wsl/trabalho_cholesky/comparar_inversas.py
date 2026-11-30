#!/usr/bin/env python3
"""Compara as inversas gravadas pelas versoes sequencial e CUDA (o saida.bin
opcional dos dois programas). Usa so a biblioteca padrao.

Uso: python3 comparar_inversas.py <inv_seq.bin> <inv_cuda.bin>

Imprime max |seq - cuda| e sai com erro se passar de 1e-10. Zero exato nao e
esperado: na GPU o nvcc junta multiplicacao e soma numa so operacao (FMA),
que arredonda uma vez em vez de duas, e os ultimos bits mudam (~1e-15).
"""
import array
import sys

LIMITE = 1e-10
BLOCO = 1 << 20  # doubles lidos por vez


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], "rb") as fa, open(sys.argv[2], "rb") as fb:
        cab_a, cab_b = fa.read(24), fb.read(24)
        if cab_a != cab_b or cab_a[:4] != b"CHOL":
            sys.exit("Erro: os arquivos nao sao do mesmo lote")
        pior = 0.0
        while True:
            da, db = fa.read(8 * BLOCO), fb.read(8 * BLOCO)
            if len(da) != len(db):
                sys.exit("Erro: os arquivos tem tamanhos diferentes")
            if not da:
                break
            a, b = array.array("d", da), array.array("d", db)
            pior = max(pior, max(abs(x - y) for x, y in zip(a, b)))
    print(f"max |seq - cuda| = {pior:.4e}")
    if pior > LIMITE:
        sys.exit(f"Erro: diferenca acima de {LIMITE:g}")
    print("OK: as duas versoes dao a mesma inversa")


if __name__ == "__main__":
    main()
