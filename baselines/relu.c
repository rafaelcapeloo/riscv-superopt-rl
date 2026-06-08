/* Função-alvo: ReLU(x) = max(x, 0), inteiro com sinal de 32 bits.
   Usada para medir o tamanho de código gerado por compiladores (RV32IMC). */
int relu(int x) {
    return x > 0 ? x : 0;
}
