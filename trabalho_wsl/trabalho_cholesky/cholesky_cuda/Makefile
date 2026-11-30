SEQ        = ../cholesky_sequencial
GERADOR    = $(SEQ)/gerar_matrizes
PYTHON     = python3
DADOS      = dados
RESULTADOS = resultados.csv

TAMANHOS = small medium large extralarge
DIMS     = 8 16 32 64
N       ?= 16
RODADAS ?= 5
AQUECIMENTO ?= 1
MATRIZES ?= 10000

# make                      compila a versao CUDA (e o gerador da pasta sequencial)
# make run-small            gera dados/small_n16.bin, roda e apaga o arquivo
#                           (o mesmo para run-medium, run-large, run-extralarge)
# make run-medium N=64      o mesmo com matrizes 64x64
# make run                  os quatro tamanhos, com N (padrao 16)
# make dims-medium          medium com n = 8, 16, 32 e 64, um de cada vez
# make teste RODADAS=5 MATRIZES=10000 N=16 [AQUECIMENTO=1]
#                           varias rodadas com rodar_testes.py da pasta
#                           sequencial; grava em resultados/ desta pasta
# make info                 mostra o nvcc, o gcc e as flags escolhidas
# make info-gpu             mostra as propriedades da GPU
#
# Cada execucao acrescenta uma linha a resultados.csv (nada vai para a tela).
# Erros vao para logs/erro_<data>_<hora>.log.

# --- nvcc -------------------------------------------------------------------
# Procura o nvcc no PATH, depois em /usr/local/cuda/bin e por fim na
# instalacao /usr/local/cuda-<versao> mais nova.
NVCC ?= $(or $(shell command -v nvcc 2>/dev/null),$(wildcard /usr/local/cuda/bin/nvcc),$(lastword $(shell ls -d /usr/local/cuda-*/bin/nvcc 2>/dev/null | sort -V)),nvcc)
NVCC_MAJOR := $(shell $(NVCC) --version 2>/dev/null | sed -n 's/.*release \([0-9]*\)\..*/\1/p')

# Binario com codigo para varias geracoes de GPU: roda em qualquer GPU que a
# versao do nvcc suporte, sem saber de antemao qual e. O CUDA 12 nao gera mais
# codigo para Kepler (sm_3x).
# So uma GPU: make GPU_GENCODE="-gencode arch=compute_37,code=sm_37"
ifeq ($(NVCC_MAJOR),11)
  SMS = 37 50 60 70 75 80 86
else ifeq ($(NVCC_MAJOR),12)
  SMS = 50 60 70 75 80 86 89 90
else ifeq ($(NVCC_MAJOR),10)
  SMS = 35 37 50 60 70 75
else
  SMS = 75 80 86 89 90
endif
ULTIMA_SM := $(lastword $(SMS))
# Codigo de maquina (SASS) para cada SM e PTX da ultima, para GPUs mais novas
GPU_GENCODE ?= $(foreach sm,$(SMS),-gencode arch=compute_$(sm),code=sm_$(sm)) \
        -gencode arch=compute_$(ULTIMA_SM),code=compute_$(ULTIMA_SM)

# Compilador do host: cada versao do nvcc aceita o gcc ate uma versao maxima
# (CUDA 11: gcc 11; CUDA 12: gcc 12). Se o gcc do sistema for mais novo, usa
# um g++ mais antigo instalado ao lado (g++-11, g++-10, ...); se nao houver,
# pede ao nvcc para aceitar o gcc do sistema mesmo assim.
GCC_MAJOR := $(shell gcc -dumpversion 2>/dev/null | cut -d. -f1)
GCC_MAX   := $(if $(filter 10,$(NVCC_MAJOR)),8,$(if $(filter 11,$(NVCC_MAJOR)),11,$(if $(filter 12,$(NVCC_MAJOR)),12,99)))
NVCC_HOST ?= $(shell if [ -n "$(GCC_MAJOR)" ] && [ "$(GCC_MAJOR)" -gt "$(GCC_MAX)" ]; then \
              v=$(GCC_MAX); while [ $$v -ge 7 ]; do \
                if command -v g++-$$v >/dev/null 2>&1; then echo "-ccbin g++-$$v"; exit 0; fi; \
                v=$$((v - 1)); done; \
              echo "-allow-unsupported-compiler"; fi)

NVCCFLAGS = -O2 $(GPU_GENCODE) $(NVCC_HOST) -Wno-deprecated-gpu-targets -Xcompiler -Wall,-Wextra -I$(SEQ)

# ----------------------------------------------------------------------------

RUNS      = $(addprefix run-,$(TAMANHOS))
DIMS_RUNS = $(addprefix dims-,$(TAMANHOS))

.PHONY: all gerador run teste compilador info info-gpu $(RUNS) $(DIMS_RUNS) clean clean-dados clean-resultados clean-logs

all: cholesky_cuda gerador

cholesky_cuda: main.cu $(SEQ)/cholesky.c $(SEQ)/lote.c $(SEQ)/cholesky.h $(SEQ)/lote.h $(SEQ)/complexo.h
	@test -n "$(NVCC_MAJOR)" || { echo "Erro: nvcc nao encontrado (PATH, /usr/local/cuda/bin, /usr/local/cuda-*/bin); instale o CUDA Toolkit ou use make NVCC=<caminho>"; exit 1; }
	$(NVCC) $(NVCCFLAGS) main.cu $(SEQ)/lote.c -o $@

# O gerador e o da versao sequencial: as duas versoes invertem as mesmas entradas
gerador:
	@$(MAKE) -s --no-print-directory -C $(SEQ) gerar_matrizes

# Gera a entrada, roda e apaga a entrada mesmo se a execucao falhar
$(RUNS): run-%: cholesky_cuda gerador
	$(GERADOR) -o $(DADOS) -n $(N) $*
	./cholesky_cuda $(DADOS)/$*_n$(N).bin $(RESULTADOS); s=$$?; rm -f $(DADOS)/$*_n$(N).bin; exit $$s

run: $(RUNS)

$(DIMS_RUNS): dims-%: cholesky_cuda gerador
	@for n in $(DIMS); do $(MAKE) --no-print-directory run-$* N=$$n || exit 1; done

teste: cholesky_cuda gerador
	@$(PYTHON) $(SEQ)/rodar_testes.py $(RODADAS) $(MATRIZES) $(N) \
		--aquecimento $(AQUECIMENTO) --programa ./cholesky_cuda

# Usado por rodar_testes.py para registrar no txt como o programa foi compilado
compilador:
	@echo "$(NVCC) $(NVCCFLAGS)"
	@$(NVCC) --version | grep release

info:
	@echo "nvcc:   $(NVCC) (CUDA $(NVCC_MAJOR))"
	@echo "gcc:    $(GCC_MAJOR) (maximo aceito por este nvcc: $(GCC_MAX))"
	@echo "host:   $(if $(strip $(NVCC_HOST)),$(NVCC_HOST),gcc do sistema)"
	@echo "SMs:    $(SMS)"
	@echo "flags:  $(NVCCFLAGS)"

info-gpu: info_gpu
	@./info_gpu

info_gpu: info_gpu.cu
	@test -n "$(NVCC_MAJOR)" || { echo "Erro: nvcc nao encontrado (PATH, /usr/local/cuda/bin, /usr/local/cuda-*/bin); instale o CUDA Toolkit ou use make NVCC=<caminho>"; exit 1; }
	$(NVCC) $(NVCCFLAGS) info_gpu.cu -o $@

clean:
	rm -f cholesky_cuda info_gpu

clean-dados:
	rm -rf $(DADOS)

clean-resultados:
	rm -rf $(RESULTADOS) resultados

clean-logs:
	rm -rf logs
