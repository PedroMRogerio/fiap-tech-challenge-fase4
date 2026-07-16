# 📈 Tech Challenge Fase 4 - Previsão de Preços de Ações com LSTM

Projeto desenvolvido para o **Tech Challenge da Fase 4** da Pós-graduação em **Machine Learning Engineering (FIAP)**.

O objetivo é desenvolver uma solução completa de Deep Learning capaz de prever o preço de fechamento de uma ação utilizando uma rede neural **Long Short-Term Memory (LSTM)**, disponibilizando o modelo através de uma **API REST** construída com **FastAPI** e preparada para execução em **Docker**.

---

# 📌 Objetivo

Construir uma pipeline completa de Machine Learning para séries temporais, contemplando:

- Coleta automática de dados financeiros;
- Pré-processamento dos dados;
- Treinamento de uma rede neural LSTM;
- Avaliação do modelo;
- Persistência do modelo treinado;
- Disponibilização via API REST;
- Containerização utilizando Docker;
- Monitoramento da aplicação.

---

# 📊 Dataset

Os dados históricos foram obtidos diretamente do **Yahoo Finance**, utilizando a biblioteca **yfinance**.

**Ticker utilizado**

```
PETR4.SA
```

Período analisado:

```
2015 até a data atual
```

Variável alvo:

```
Preço de Fechamento (Close)
```

---

# 🧠 Arquitetura da Rede Neural

O modelo foi desenvolvido utilizando uma arquitetura LSTM composta por:

```
Entrada
↓

LSTM (64 neurônios)

↓

Dropout (20%)

↓

LSTM (32 neurônios)

↓

Dropout (20%)

↓

Dense (16 neurônios)

↓

Dense (1 neurônio)
```

Otimizador:

```
Adam
```

Função de perda:

```
Mean Squared Error (MSE)
```

---

# 📈 Pipeline

O projeto segue o fluxo abaixo:

```
Yahoo Finance
        │
        ▼
Coleta dos dados
        │
        ▼
Pré-processamento
        │
        ▼
Normalização
        │
        ▼
Criação das Sequências
        │
        ▼
Treinamento LSTM
        │
        ▼
Avaliação
        │
        ▼
Salvamento do Modelo
        │
        ▼
FastAPI
        │
        ▼
Docker
        │
        ▼
Monitoramento
```

---

# 📉 Métricas

As métricas utilizadas para avaliar o modelo foram:

- MAE
- RMSE
- MAPE

Exemplo obtido durante o treinamento:

| Métrica | Resultado |
|---------|-----------|
| MAE | 1.06 |
| RMSE | 1.46 |
| MAPE | 2.81% |

---

# 📂 Estrutura do Projeto

```
tech-challenge-fase-4/

│
├── app/
│   ├── main.py
│   └── schemas.py
│
├── src/
│   ├── data.py
│   ├── preprocessing.py
│   └── train.py
│
├── models/
│   ├── lstm_model.keras
│   ├── scaler.pkl
│   └── metadata.json
│
├── data/
│
├── tests/
│
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
├── README.md
└── .gitignore
```

---

# ⚙️ Como executar

## Clonar o projeto

```bash
git clone https://github.com/SEU_USUARIO/tech-challenge-fase-4.git
```

---

## Criar ambiente virtual

```bash
python -m venv .venv
```

Windows

```bash
.venv\Scripts\activate
```

Linux

```bash
source .venv/bin/activate
```

---

## Instalar dependências

```bash
pip install -r requirements.txt
```

---

## Baixar os dados

```bash
python -m src.data
```

---

## Treinar o modelo

```bash
python -m src.train
```

---

## Executar a API

```bash
uvicorn app.main:app --reload
```

Swagger:

```
http://127.0.0.1:8000/docs
```

---

# 🐳 Docker

Construir imagem

```bash
docker build -t tech-challenge-lstm .
```

Executar

```bash
docker run -p 8000:8000 tech-challenge-lstm
```

---

# 📡 Endpoints

## Health Check

```
GET /health
```

---

## Informações do modelo

```
GET /model-info
```

---

## Previsão

```
POST /predict
```

Exemplo:

```json
{
  "prices":[
    ...
  ]
}
```

---

## Previsão automática

```
GET /predict/latest
```

---

# 📊 Monitoramento

O projeto possui integração com Prometheus para monitoramento da API.

Endpoint:

```
/metrics
```

São monitoradas informações como:

- Tempo de resposta
- Quantidade de requisições
- Erros HTTP
- Utilização da API

---

# 🎯 Resultados

O modelo conseguiu aprender padrões temporais presentes na série histórica da PETR4, obtendo um erro percentual médio inferior a **3%** durante os testes.

Embora modelos LSTM consigam capturar dependências temporais, o mercado financeiro sofre influência de fatores externos (notícias, economia, política, eventos globais etc.), o que limita a capacidade preditiva baseada apenas no histórico de preços.

https://www.linkedin.com/in/pedromrogerio/
