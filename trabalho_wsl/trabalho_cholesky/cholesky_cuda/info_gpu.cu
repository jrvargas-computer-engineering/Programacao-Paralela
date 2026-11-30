/* Propriedades da GPU que importam para a versao CUDA. concurrentManagedAccess
 * = 0 (Kepler) indica memoria unificada sem migracao sob demanda. */
#include <stdio.h>

int main(void) {
    int quantas = 0;
    if (cudaGetDeviceCount(&quantas) != cudaSuccess || quantas == 0) {
        printf("Nenhuma GPU CUDA encontrada\n");
        return 1;
    }
    for (int d = 0; d < quantas; d++) {
        cudaDeviceProp p;
        cudaGetDeviceProperties(&p, d);
        printf("GPU %d: %s (sm_%d%d)\n", d, p.name, p.major, p.minor);
        printf("  SMs: %d, threads residentes por SM: %d, warp: %d\n",
               p.multiProcessorCount, p.maxThreadsPerMultiProcessor, p.warpSize);
        printf("  memoria global: %.1f GB, shared por bloco: %zu KB\n",
               p.totalGlobalMem / 1e9, p.sharedMemPerBlock / 1024);
        printf("  managedMemory=%d concurrentManagedAccess=%d\n",
               p.managedMemory, p.concurrentManagedAccess);
        /* Linha para scripts (medicoes.py estima se cada lote cabe na GPU) */
        printf("  dados: sms=%d threads_sm=%d memoria=%zu\n", p.multiProcessorCount,
               p.maxThreadsPerMultiProcessor, p.totalGlobalMem);
    }
    return 0;
}
