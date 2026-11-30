# Inversão em lote por Cholesky: versão CUDA 1 (uma thread por matriz)

Inverte na GPU lotes de matrizes hermitianas definidas positivas n×n
(complexas, em double). As 3 etapas são as mesmas funções da versão sequencial (`../cholesky_sequencial/cholesky.c`):
fatoração de Cholesky, inversão de G por substituição direta e
A⁻¹ = (G⁻¹)ᴴ·G⁻¹. Cada thread da GPU inverte matrizes inteiras, de forma
independente.

## Como rodar

Requisitos: nvcc (CUDA Toolkit), GPU NVIDIA, gcc e a pasta
`../cholesky_sequencial` ao lado desta, de onde vêm o código das 3 etapas, o
gerador de entradas e o script de testes.

| comando                 | o que faz                                                  |
|-------------------------|------------------------------------------------------------|
| `make`                  | compila (e o gerador, na pasta sequencial)                 |
| `make run-medium`       | gera a entrada, roda e apaga a entrada (n = 16)            |
| `make run-medium N=64`  | o mesmo com matrizes 64×64                                 |
| `make run`              | os quatro tamanhos (small, medium, large, extralarge)      |
| `make dims-medium`      | medium com n = 8, 16, 32 e 64                              |
| `make teste RODADAS=5 MATRIZES=10000 N=16` | várias rodadas, com tabela em `resultados/` desta pasta |
| `make info`             | nvcc, gcc e flags escolhidas                               |
| `make info-gpu`         | modelo, SMs, memória e suporte a memória unificada da GPU  |

Sem o make: `./cholesky_cuda <entrada.bin> <resultados.csv> [saida.bin]`. O
CSV tem `versao,n,matrizes,tempo_s,tempo_h2d_s,tempo_kernel_s,tempo_d2h_s,erro_max`.
`tempo_s` é a soma da cópia de ida, do kernel e da cópia de volta, e é o
número que se compara com o `tempo_s` da versão sequencial. Formato das
entradas, logs e verificação são os da versão sequencial.

## GPU alvo

| item          | valor                                      |
|---------------|--------------------------------------------|
| GPU           | NVIDIA GeForce RTX 3050 Laptop, 4 GB       |
| arquitetura   | Ampere (sm_86)                             |
| sistema       | Windows com WSL2, Ubuntu 22.04             |
| driver NVIDIA | 511.65                                     |
| CUDA (nvcc)   | 11.5 (V11.5.119)                           |
| gcc           | 11                                         |

O Makefile detecta a versão do nvcc e escolhe sozinho as arquiteturas e o
compilador do host. `make info` mostra o que foi escolhido.

## Como foi paralelizado

As matrizes do lote não dependem umas das outras. O kernel `inverte_lote` dá
a cada thread as matrizes t, t + T, t + 2T, ... e chama `cholesky_inverse` para
cada uma. Cada thread tem a sua área de trabalho (`W` e `inv_diag`), alocada
uma vez e reaproveitada a cada matriz.

```
host                                  GPU
----                                  ---
lê o lote (memória pinned)
cudaMemcpy  A  ───────────────────▶  d_A
inverte_lote<<<blocos, 256>>>         thread t: matrizes t, t+T, t+2T, ...
                                        cholesky_inverse(d_A[m]) → d_inversas[m]
cudaMemcpy  inversas  ◀────────────  d_inversas
verifica max |A·A⁻¹ − I|
```

## Recursos do CUDA usados e por quê

As citações são literais, do material da disciplina. O material de HIP vale
para CUDA porque a API é a mesma com o prefixo trocado:

> "Syntactically similar to CUDA. Most CUDA API calls can be converted in
> place: cuda -> hip"
> — `01-Intro-to-GPUs-and-HIP-1.pdf`, slide 18

### 1. Kernel `__global__` e funções `__host__ __device__`

> "The `__global__` keyword indicates that the following function will run on
> the GPU, and can be invoked **globally**, which in this context means either
> by the CPU, or, by the GPU."
> — `AC_CUDA_C.ipynb`, seção *Writing Application Code for the GPU*

> "`__host__ __device__` functions:
> • Can be called from `__global__`, `__device__`, and host functions.
> • Will execute on SIMD units when called from device code!"
> — `01-Intro-to-GPUs-and-HIP-1.pdf`, slide 70 (*Function Qualifiers*)

`inverte_lote` é o kernel. As funções das 3 etapas e as operações com
complexos levam a marca `HD`, que vira `__host__ __device__` no nvcc e nada no
gcc. Assim a GPU executa o mesmo algoritmo otimizado e medido na versão
sequencial.

### 2. Grid-stride loop

> "Either by choice, often to create the most performant execution
> configuration, or out of necessity, the number of threads in a grid may be
> smaller than the size of a data set. [...] One common method to do this is
> to use a **grid-stride loop** within the kernel."
> — `AC_CUDA_C.ipynb`, seção *Grid-Stride Loops*

O lote chega a 500.000 matrizes, bem mais que as threads do grid. Com o
grid-stride, qualquer grid cobre o lote, e cada thread reaproveita a sua área
de trabalho. Sem ele, seria preciso uma área de trabalho por matriz, que
ocuparia tanta memória quanto o próprio lote.

### 3. Tamanho do bloco e do grid

> "*choosing a block size that has a number of threads that is a multiple of
> 32.*"
>
> "*choosing a grid size that has a number of blocks that is a multiple of the
> number of SMs on a given GPU.*"
> — `Unified Memory.ipynb`, seção *Streaming Multiprocessors and Warps*

> "the number of SMs should not be hard-coded into a code bases. Rather, this
> information should be acquired programatically."
> — mesmo notebook, seção *Programmatically Querying GPU Device Properties*

O bloco tem 256 threads. O número de blocos vem de `cudaGetDeviceProperties`:
`multiProcessorCount × (maxThreadsPerMultiProcessor / 256)`, que enche todos
os SMs (na RTX 3050 Laptop, 16 SMs × 6 = 96 blocos, ou 24.576 threads). Lotes menores lançam só os
blocos necessários.

### 4. `cudaMalloc`, `cudaMallocHost` e `cudaMemcpy`, sem memória unificada

> "`cudaMalloc` will allocate memory directly to the active GPU. This prevents
> all GPU page faults."
>
> "`cudaMallocHost` will allocate memory directly to the CPU. It also "pins"
> the memory, or page locks it, which will allow for asynchronous copying of
> the memory to and from a GPU. Too much pinned memory can interfere with CPU
> performance, so use it only with intention."
> — `Streaming and Visual Profiling.ipynb`, seção *Manual Device Memory
> Allocation and Copying*

> "There are times - for example when data needs are known prior to runtime,
> and large contiguous blocks of memory are required - when the overhead of
> page faulting and migrating data on demand incurs an overhead cost that
> would be better avoided."
> — `Unified Memory.ipynb`, seção *Unified Memory Migration*

> "Host<->Device effective data transfer rate increases significantly when
> host memory is pinned."
> — `01-Intro-to-GPUs-and-HIP-1.pdf`, slide 61 (*Pinned Memory*)

O tamanho do lote é conhecido antes do kernel, e a memória se resume a poucos
blocos grandes. Por isso a alocação é manual: `cudaMalloc` na GPU, memória
pinned só para a entrada e as inversas, e uma cópia de ida e uma de volta.
Além disso, no WSL a memória unificada não tem migração de páginas sob
demanda nem `cudaMemPrefetchAsync` (`make info-gpu` mostra
`concurrentManagedAccess=0`).

### 5. Verificação de erros

> "To check for errors occurring at the time of a kernel launch [...] CUDA
> provides the `cudaGetLastError` function"
>
> "in order to catch errors that occur asynchronously, for example during the
> execution of an asynchronous kernel, it is essential to check the status
> returned by a subsequent synchronizing CUDA runtime API call, such as
> `cudaDeviceSynchronize`"
> — `AC_CUDA_C.ipynb`, seção *Error Handling*

Toda chamada passa pela macro `CUDA_CHECK`, no estilo do `HIP_CHECK` do slide
32 de `01-Intro-to-GPUs-and-HIP-1.pdf`. O lançamento é conferido com
`cudaGetLastError()` e a execução com `cudaDeviceSynchronize()`, e a mensagem
vai para `logs/`.

### 6. Medida de tempo com eventos

> "`hipEventElapsedTime(&time, startEvent, endEvent);`
> • Returns the time in ms between when two events, startEvent and endEvent,
> completed
> • Can be very useful for timing kernels/memcpys"
> — `01-Intro-to-GPUs-and-HIP-1.pdf`, slide 66 (*Events*)

Quatro eventos separam a cópia de ida, o kernel e a cópia de volta. A
criação do contexto (`cudaFree(0)`) e um lançamento vazio do kernel acontecem
antes da medida, porque custam centenas de milissegundos só na primeira vez.

### 7. Operação atômica para matrizes inválidas

> "Atomic functions: [...] Can be called by multiple threads in device code
> • Performed in a conflict-free manner"
> — `01-Intro-to-GPUs-and-HIP-1.pdf`, slide 90 (*Atomic Operations*)

Várias threads podem encontrar matrizes que não são definidas positivas ao
mesmo tempo. Cada uma faz `atomicMin` de `matriz × n + pivô` numa variável de
64 bits, e o host informa a primeira, com a mesma mensagem da versão
sequencial.

## Limitações (para a versão 2)

- Acessos à memória não coalescidos: threads vizinhas leem matrizes que estão
  a 16·n² bytes de distância.
- Pouco paralelismo nos lotes pequenos: o `small` tem 1.000 threads, e a RTX
  3050 comporta 24.576.
- Memória compartilhada não é usada: uma matriz 16×16 (4 KB) caberia num
  bloco, e as colunas de G⁻¹, por exemplo, poderiam ser calculadas em
  paralelo.
