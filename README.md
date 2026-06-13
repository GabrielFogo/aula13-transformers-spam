# Aula 13 — Classificação de Spam com Transformers e Self-Attention

Construção de uma arquitetura **Transformer** do zero, com **self-attention**, aplicada
à classificação de mensagens como spam ou não-spam (ham).

## Tópicos abordados
- Token Embedding + Position Embedding (representação com posição)
- Mecanismo de Self-Attention com Query, Key e Value
- Pooling global (média) da sequência
- Classificação binária com Softmax (Ham vs. Spam)
- Visualização da matriz de auto-atenção

## Tecnologias
- PyTorch (arquitetura Transformer customizada)
- pandas (carregamento do `spam.csv` — 5.572 mensagens)
- `torch.nn.CrossEntropyLoss`
- matplotlib e seaborn (visualização da matriz de atenção)
- Processamento em GPU/CUDA

## Arquivos
- `aula13.ipynb` — notebook da aula
- `spam.csv` — dataset de mensagens rotuladas (ham/spam)

## Como executar
```bash
pip install torch pandas matplotlib seaborn
jupyter notebook aula13.ipynb
```
