SEQ  = cholesky_sequencial
CUDA = cholesky_cuda
PYTHON = python3
SHELL  = /bin/bash

RODADAS     ?= 5
AQUECIMENTO ?= 1

# Grade completa: todo n com todo tamanho de lote (small a extralarge)
LOTES ?= 1000 10000 100000 500000
DIMS  ?= 8 16 32 64

# make run          compila, verifica, mede e gera relatorio_final.txt
# make              compila as duas versoes
# make verificar    inverte o mesmo lote nas duas versoes e compara as inversas
# make medicoes     roda make teste nas duas versoes para cada configuracao
#                   e gera resumo.txt / resumo.csv (tempos e speedup)
# make relatorio    so refaz resumo e relatorio_final.txt a partir dos
#                   resultados ja gravados
# make info         nvcc, gcc, flags e propriedades da GPU
# make clean        apaga os executaveis
# Cada versao tem o seu Makefile e README nas pastas cholesky_sequencial/ e
# cholesky_cuda/, com alvos para rodar um conjunto de cada vez.

.PHONY: all run verificar medicoes relatorio info clean clean-resultados

all:
	$(MAKE) -C $(SEQ)
	$(MAKE) -C $(CUDA)

run: all
	@$(MAKE) --no-print-directory verificar
	@$(MAKE) --no-print-directory medicoes
	@$(PYTHON) resumo.py --relatorio | tail -n 1

# A saida tambem vai para verificacao.txt, que entra no relatorio final
verificar: all
	@{ $(SEQ)/gerar_matrizes -o dados -n 16 medium && \
	   $(SEQ)/cholesky dados/medium_n16.bin /dev/null dados/inv_seq.bin && \
	   $(CUDA)/cholesky_cuda dados/medium_n16.bin /dev/null dados/inv_cuda.bin && \
	   $(PYTHON) comparar_inversas.py dados/inv_seq.bin dados/inv_cuda.bin; \
	   s=$$?; rm -rf dados; \
	   if [ $$s -ne 0 ]; then echo "FALHOU (veja cholesky_*/logs/)"; fi; exit $$s; \
	 } 2>&1 | tee verificacao.txt; exit $${PIPESTATUS[0]}

medicoes: all
	@$(PYTHON) medicoes.py --lotes "$(LOTES)" --dims "$(DIMS)" \
		--rodadas $(RODADAS) --aquecimento $(AQUECIMENTO)

relatorio:
	@$(PYTHON) resumo.py --relatorio

info:
	@$(MAKE) -s --no-print-directory -C $(CUDA) info
	@$(MAKE) -s --no-print-directory -C $(CUDA) info-gpu

clean:
	$(MAKE) -C $(SEQ) clean
	$(MAKE) -C $(CUDA) clean

clean-resultados:
	$(MAKE) -C $(SEQ) clean-resultados
	$(MAKE) -C $(CUDA) clean-resultados
	rm -f resumo.txt resumo.csv verificacao.txt falhas.txt relatorio_final.txt
