# Inversão em lote por Cholesky: versão CUDA 2 (uma thread por matriz, matrizes intercaladas)

Inverte na GPU lotes de matrizes hermitianas definidas positivas n×n
(complexas, em double). As 3 etapas são as mesmas funções da versão sequencial (`../cholesky_sequencial/cholesky.c`):
fatoração de Cholesky, inversão de G por substituição direta e
A⁻¹ = (G⁻¹)ᴴ·G⁻¹. Cada thread da GPU inverte matrizes inteiras, de forma
independente. Na memória da GPU, as matrizes ficam intercaladas: o elemento
(i, j) de todas elas ocupa posições vizinhas, e as threads de um warp leem
endereços vizinhos.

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
CSV tem `versao,n,matrizes,tempo_s,tempo_h2d_s,tempo_kernel_s,tempo_d2h_s,tempo_transposicao_s,erro_max`.
`tempo_s` é a soma da cópia de ida, dos kernels e da cópia de volta, e é o
número que se compara com o `tempo_s` da versão sequencial. `tempo_kernel_s`
inclui as duas transposições do lote; `tempo_transposicao_s` mostra só a parte
delas. Formato das
entradas, logs e verificação são os da versão sequencial.

## GPU alvo

| item          | valor                                      |
|---------------|--------------------------------------------|
| GPU           | NVIDIA GeForce RTX 3050 Laptop, 4 GB       |
| arquitetura   | Ampere (sm_86)                             |
| sistema       | Windows com WSL2, Ubuntu 22.04             |
| driver NVIDIA | 621.40                                     |
| CUDA (nvcc)   | 11.5 (V11.5.119)                           |
| gcc           | 11                                         |

O Makefile detecta a versão do nvcc e escolhe sozinho as arquiteturas e o
compilador do host. `make info` mostra o que foi escolhido.

## Como foi paralelizado

As matrizes do lote não dependem umas das outras. O kernel `inverte_lote` dá
a cada thread as matrizes t, t + T, t + 2T, ... e chama `cholesky_inverse` para
cada uma. Cada thread tem a sua área de trabalho (`W` e `inv_diag`), alocada
uma vez e reaproveitada a cada matriz.

O arquivo guarda cada matriz contígua. Se a GPU usasse esse formato, as 32
threads de um warp leriam, ao mesmo tempo, 32 endereços a 16·n² bytes um do
outro (4 KB com n = 16). Por isso o lote é transposto na GPU: o elemento (i, j)
da matriz m vai para a posição (i·n + j)·count + m, e as threads vizinhas, que
tratam matrizes vizinhas, leem endereços vizinhos. As áreas de trabalho são
intercaladas do mesmo jeito, com passo igual ao número de threads. As funções
das 3 etapas recebem esse passo como parâmetro; na versão sequencial ele vale 1.

```
host                                  GPU
----                                  ---
lê o lote (memória pinned)
cudaMemcpy  A  ───────────────────▶  d_inversas          (matriz a matriz)
transpoe<<<ladrilhos, 32×8>>>         d_inversas → d_A      (intercalado)
inverte_lote<<<blocos, 256>>>         thread t: matrizes t, t+T, t+2T, ...
                                        d_A → d_inversas     (intercalado)
transpoe<<<ladrilhos, 32×8>>>         d_inversas → d_A      (matriz a matriz)
cudaMemcpy  inversas  ◀────────────  d_A
verifica max |A·A⁻¹ − I|
```

As transposições usam só os dois buffers do lote, então a versão 2 ocupa a
mesma memória da versão 1.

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

O tamanho do lote é conhecido antes dos kernels, e a memória se resume a poucos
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

Seis eventos separam a cópia de ida, cada transposição, a inversão e a cópia
de volta. A criação do contexto (`cudaFree(0)`) e um lançamento vazio de cada
kernel acontecem antes da medida, porque custam centenas de milissegundos só
na primeira vez.

### 7. Operação atômica para matrizes inválidas

> "Atomic functions: [...] Can be called by multiple threads in device code
> • Performed in a conflict-free manner"
> — `01-Intro-to-GPUs-and-HIP-1.pdf`, slide 90 (*Atomic Operations*)

Várias threads podem encontrar matrizes que não são definidas positivas ao
mesmo tempo. Cada uma faz `atomicMin` de `matriz × n + pivô` numa variável de
64 bits, e o host informa a primeira, com a mesma mensagem da versão
sequencial.

### 8. Layout das matrizes na memória

> "Manter um núcleo algorítmico reutilizável em CPUs e GPUs, com
> memória/layout ajustáveis por backend."
> — `Aula-Modelos-GPU.pdf`, slide 20 (*Kokkos*)

> "View<float**>: array 2D. LayoutRight: última dimensão contígua;
> LayoutLeft: primeira."
> — mesmo PDF, slide 22 (*Kokkos: espaços de execução e layout são centrais*)

É a ideia da versão 2: o mesmo código das 3 etapas, com um layout para cada
processador. Na CPU, cada matriz é contígua (o índice da matriz é a primeira
dimensão, como no `LayoutRight`). Na GPU, o índice da matriz é a dimensão
contígua (como no `LayoutLeft`). O passo entre elementos, parâmetro das
funções, escolhe o layout.

O material não detalha a regra da NVIDIA para juntar acessos. Pela
documentação do CUDA, fora do material, os acessos das threads de um warp a
endereços vizinhos são atendidos com poucas transações de memória
(coalescência), e endereços espalhados exigem uma transação para cada um.

### 9. Memória compartilhada na transposição

> "Stack variables declared as `__shared__`:
> • Allocated once per block in LDS memory
> • Shared and accessible by all threads in the same block
> • Access is faster than device global memory (but slower than register)"
> — `01-Intro-to-GPUs-and-HIP-1.pdf`, slide 73

> "`__syncthreads()`:
> • Blocks a wavefront from continuing execution until all wavefronts have
> reached `__syncthreads()`
> • Memory transactions made by a thread before `__syncthreads()` are visible
> to all other threads in the block after `__syncthreads()`"
> — mesmo PDF, slide 75 (*Thread Synchronization*)

Uma transposição direta leria a entrada em endereços vizinhos mas escreveria a
saída em endereços espalhados, ou o contrário. O kernel `transpoe` copia um
ladrilho de 32×32 elementos para a memória `__shared__` lendo linhas da
entrada, espera todas as threads do bloco com `__syncthreads()` e escreve o
ladrilho lendo colunas. Assim, leituras e escritas na memória global são em
endereços vizinhos. O ladrilho tem uma coluna a mais (32×33) para que as
threads de um warp não caiam no mesmo banco da memória compartilhada.

## Da versão 1 para a 2

A versão 1 usava o lote no formato do arquivo, cada matriz contígua. Na RTX
3050 Laptop, ela teve speedup total de 1,0× a 1,9× sobre a sequencial, e o
tempo do kernel por matriz crescia com o tamanho do lote (n = 16: 1,5 µs com
1.000 matrizes e 2,7 µs com 100.000), sinal de que o gargalo era o acesso à
memória e não as contas. A versão 2 muda só o layout na GPU; o algoritmo, a
grade e a memória ocupada são os mesmos.

## Limitações

- Pouco paralelismo nos lotes pequenos: o `small` tem 1.000 threads, e a RTX
  3050 comporta 24.576.
- A inversão de uma matriz continua numa só thread. Uma matriz 16×16 (4 KB)
  caberia na memória compartilhada de um bloco, e as threads do bloco poderiam
  dividir as etapas: as colunas de G⁻¹, por exemplo, são independentes.
- As GPUs GeForce fazem contas em double a 1/64 da velocidade de float, e o
  trabalho usa só double.
