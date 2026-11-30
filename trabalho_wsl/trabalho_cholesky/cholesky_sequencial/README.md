# Inversão em lote por Cholesky: versão sequencial

Inverte lotes de matrizes hermitianas definidas positivas n×n (complexas, em
double), como as HᴴH + σ²I que os detectores MMSE de sistemas MIMO (por
exemplo, no uplink do 5G) invertem a cada subportadora. São 3 etapas:
fatoração de Cholesky (A = G·Gᴴ), inversão de G por substituição direta e
A⁻¹ = (G⁻¹)ᴴ·G⁻¹. Esta é a linha de base da versão CUDA; as otimizações estão
em `OTIMIZACOES.txt`.

## Como rodar

Requisitos: gcc com C99 e, só para `make teste`, Python 3 (biblioteca padrão).
O programa é compilado com `gcc -std=c99 -O2 -Wall -Wextra`, sem flags
específicas de arquitetura, para que a comparação com a GPU meça o algoritmo.

| comando                 | o que faz                                                  |
|-------------------------|------------------------------------------------------------|
| `make`                  | compila o programa e o gerador de matrizes                 |
| `make run-medium`       | gera a entrada, roda e apaga a entrada (n = 16)            |
| `make run-medium N=64`  | o mesmo com matrizes 64×64                                 |
| `make run`              | os quatro tamanhos (small, medium, large, extralarge)      |
| `make dims-medium`      | medium com n = 8, 16, 32 e 64                              |
| `make teste RODADAS=5 MATRIZES=10000 N=16` | várias rodadas, com tabela e estatísticas em `resultados/` |
| `make clean`            | apaga os executáveis (`clean-resultados`, `clean-logs` e `clean-dados` apagam o resto) |

Os alvos `run-*` e `dims-*` existem para os quatro tamanhos. Sem o make:
`./cholesky <entrada.bin> <resultados.csv> [saida.bin]`, em que o `saida.bin`
opcional grava as inversas.

### Saída e erros

Nada é impresso na tela. Cada execução acrescenta uma linha a
`resultados.csv`:

```
versao,n,matrizes,tempo_s,erro_max
sequencial,16,10000,0.044669,2.1094e-15
```

- `tempo_s`: só o laço de inversão do lote; leitura, escrita e verificação
  ficam de fora. A memória das inversas é tocada antes da medida, para que as
  falhas de página da primeira escrita não entrem no tempo.
- `erro_max`: max |A·A⁻¹ − I| no lote. Acima de 1e-8 o programa sai com erro.

Erros vão para `logs/erro_<data>_<hora>.log`, criado só quando há erro, e o
programa sai com código 1 sem gravar no CSV.

### `make teste`

O script `rodar_testes.py` compila se preciso, gera uma entrada com semente 0,
descarta AQUECIMENTO rodadas (padrão 1) e mede RODADAS rodadas. Ele grava em
`resultados/` um `.txt` com a tabela e o ambiente (máquina, CPU, GPU se
houver, carga, compilador) e um `.csv` com uma linha por rodada. A métrica
principal é a mediana. `NUCLEO=c` fixa as rodadas num núcleo. Com
`--programa`, o mesmo script mede a versão CUDA, que grava colunas extras de
tempo.

## Entradas

`gerar_matrizes` cria A = HᴴH/L + 0,1·I, com H de L×n (L = 2n) e elementos
gaussianos complexos. As matrizes são bem condicionadas, então a inversão sem
pivotamento funciona. As entradas são apagadas depois de cada execução e
geradas de novo, sempre iguais: semente fixa por conjunto (small 1, medium 2,
large 3, extralarge 4) e gerador próprio (xoshiro256**). As funções `log`,
`sin` e `cos` da libc podem mudar o último bit entre versões; para conferir,
compare o hash (`./gerar_matrizes -n 16 medium` e `sha256sum
dados/medium_n16.bin`). Referências com gcc 13.3 e glibc 2.39:

| entrada          | sha256                                                             |
|------------------|--------------------------------------------------------------------|
| `medium_n16.bin` | `a2676ba19f680527abb20fd9aeb41d3d39c8ae0f554f55e6cd9193dc6357e75c` |
| `small_n32.bin`  | `fdb5881bd1970a13f5e8f899709739bb64f74d1002c65af533623b19c72519ae` |

Cada matriz ocupa 16·n² bytes, e o programa guarda a entrada e as inversas na
memória ao mesmo tempo (RAM ≈ 2× o arquivo):

| conjunto   | matrizes | n = 8  | n = 16 | n = 32  | n = 64    |
|------------|---------:|-------:|-------:|--------:|----------:|
| small      |    1.000 |   1 MB |   4 MB |   16 MB |     66 MB |
| medium     |   10.000 |  10 MB |  41 MB |  164 MB |    655 MB |
| large      |  100.000 | 102 MB | 410 MB |  1,6 GB |    6,6 GB |
| extralarge |  500.000 | 512 MB | 2,0 GB |  8,2 GB | **33 GB** |
