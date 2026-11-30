CC      = gcc
CFLAGS  = -std=c99 -O2 -Wall -Wextra
LDLIBS  = -lm
PYTHON  = python3
DADOS   = dados
RESULTADOS = resultados.csv

TAMANHOS = small medium large extralarge
DIMS     = 8 16 32 64
N       ?= 16
RODADAS ?= 5
AQUECIMENTO ?= 1
MATRIZES ?= 10000

# make                      compila o programa sequencial e o gerador de matrizes
# Cada execucao acrescenta uma linha a resultados.csv (nada vai para a tela).
# Erros vao para logs/erro_<data>_<hora>.log.
# make run-small            gera dados/small_n16.bin, roda e apaga o arquivo
#                           (o mesmo para run-medium, run-large, run-extralarge)
# make run-medium N=64      o mesmo com matrizes 64x64
# make run                  os quatro tamanhos, com N (padrao 16)
# make dims-medium          medium com n = 8, 16, 32 e 64, um de cada vez
#                           (o mesmo para dims-small, dims-large, dims-extralarge)
# make teste RODADAS=5 MATRIZES=10000 N=16 [AQUECIMENTO=1] [NUCLEO=c]
#                           AQUECIMENTO rodadas descartadas + RODADAS medidas;
#                           grava resultados/teste_n<N>_m<MATRIZES>_<data>_<hora>
#                           .txt (tabela) e .csv (uma linha por rodada)
#
# Numero de matrizes por tamanho: 1.000 / 10.000 / 100.000 / 500.000, igual
# para qualquer n. O arquivo tem 16 * n^2 bytes por matriz e o programa precisa
# do dobro em RAM: veja a tabela de tamanhos no README antes de rodar
# large ou extralarge com n grande.

RUNS      = $(addprefix run-,$(TAMANHOS))
DIMS_RUNS = $(addprefix dims-,$(TAMANHOS))

all: cholesky gerar_matrizes

.PHONY: all run teste compilador $(RUNS) $(DIMS_RUNS) clean clean-dados clean-resultados clean-logs

cholesky: main.c cholesky.c lote.c cholesky.h lote.h complexo.h
	$(CC) $(CFLAGS) main.c cholesky.c lote.c -o $@ $(LDLIBS)

gerar_matrizes: gerar_matrizes.c complexo.h
	$(CC) $(CFLAGS) gerar_matrizes.c -o $@ $(LDLIBS)

# Gera a entrada, roda e apaga a entrada mesmo se a execucao falhar
$(RUNS): run-%: cholesky gerar_matrizes
	./gerar_matrizes -o $(DADOS) -n $(N) $*
	./cholesky $(DADOS)/$*_n$(N).bin $(RESULTADOS); s=$$?; rm -f $(DADOS)/$*_n$(N).bin; exit $$s

run: $(RUNS)

$(DIMS_RUNS): dims-%: cholesky
	@for n in $(DIMS); do $(MAKE) --no-print-directory run-$* N=$$n || exit 1; done

teste: cholesky gerar_matrizes
	@$(PYTHON) rodar_testes.py $(RODADAS) $(MATRIZES) $(N) \
		--aquecimento $(AQUECIMENTO) $(if $(NUCLEO),--nucleo $(NUCLEO))

# Usado por rodar_testes.py para registrar no txt como o programa foi compilado
compilador:
	@echo "$(CC) $(CFLAGS)"
	@$(CC) --version | head -n 1

clean:
	rm -f cholesky gerar_matrizes

clean-dados:
	rm -rf $(DADOS)

clean-resultados:
	rm -rf $(RESULTADOS) resultados

clean-logs:
	rm -rf logs
