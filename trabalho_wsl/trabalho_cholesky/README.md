# Inversão em lote de matrizes por Cholesky: sequencial × CUDA (WSL2)

Inverte lotes de matrizes hermitianas definidas positivas n×n (complexas, em
double) por fatoração de Cholesky. Essa inversão aparece, por exemplo, nos
detectores MMSE de sistemas MIMO, como no uplink do 5G: para cada
subportadora, o receptor inverte HᴴH + σ²I, sendo H a matriz do canal. São
milhares de matrizes pequenas e independentes, o que combina com a GPU. As
entradas de teste seguem esse modelo (n usuários, 2n antenas).

| pasta                  | versão                                                    |
|------------------------|-----------------------------------------------------------|
| `cholesky_sequencial/` | C sequencial (linha de base), gerador de entradas e script de testes |
| `cholesky_cuda/`       | CUDA, uma thread da GPU por matriz, com as matrizes intercaladas na memória da GPU; o README justifica os recursos usados com citações do material da disciplina |

## Requisitos

- Ubuntu 22.04 (nativo ou WSL2) com GPU NVIDIA
- driver NVIDIA com suporte a CUDA 11.5 ou mais novo (série 495+)
- CUDA Toolkit 11.5 (nvcc), gcc 11, make e Python 3 (só a biblioteca padrão)

O Makefile detecta a versão do nvcc e escolhe as flags sozinho; não é preciso
configurar nenhuma variável de ambiente.

## Uso

| comando          | o que faz                                                      |
|------------------|----------------------------------------------------------------|
| `make`           | compila as duas versões                                        |
| `make run`       | compila, verifica, mede tudo e grava `relatorio_final.txt`     |
| `make verificar` | inverte o mesmo lote nas duas versões e compara as inversas    |
| `make medicoes`  | só as medições; gera `resumo.txt` e `resumo.csv`               |
| `make relatorio` | refaz o `relatorio_final.txt` com os resultados já gravados    |
| `make info`      | nvcc, gcc, flags escolhidas e propriedades da GPU              |
| `make clean`     | apaga os executáveis                                           |

As medições cobrem n = 8, 16, 32 e 64, cada um com 1.000, 10.000, 100.000 e
500.000 matrizes (small, medium, large e extralarge). Cada teste tem 1 rodada
de aquecimento e 5 medidas, e a métrica é a mediana. O tempo CUDA inclui as
cópias entre CPU e GPU; o resumo também mostra o speedup só dos kernels (transposições e inversão). As
combinações que não cabem na memória da GPU ou da RAM são puladas nas duas
versões, com o motivo registrado no relatório.

## GPU alvo

NVIDIA GeForce RTX 3050 Laptop, arquitetura Ampere (sm_86): 16 SMs e 4 GB,
com double a 1/64 da velocidade do float. Como o trabalho usa só double, o
speedup tende a ser menor que numa GPU de computação, como as Tesla.

Os testes foram feitos com Windows + WSL2 (Ubuntu 22.04), driver 621.40,
CUDA 11.5 (V11.5.119) e gcc 11.

Com 4 GB, ficam de fora n = 16 com 500.000 matrizes, n = 32 com 100.000 e
500.000 e n = 64 com 100.000 e 500.000.
