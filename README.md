# Resíduos Sólidos de Fortaleza: que resíduo é esse e quanto ele pesa?

Projeto da disciplina de Ciência de Dados da Universidade de Fortaleza (UNIFOR), orientado pela
profa. Cynthia Maia. Todo caminhão que leva resíduo de Fortaleza e Caucaia ao aterro de Caucaia
(ASMOC) passa pela balança, e a Prefeitura publica essas pesagens no Portal de Dados Abertos.

O trabalho responde a duas perguntas:

1. **Classificação:** só com os dados da balança, do caminhão, da empresa e do lugar de coleta,
   dá para dizer qual é o tipo de resíduo de cada pesagem?
2. **Regressão:** dá para estimar o peso líquido de cada carga?

No fim, comparamos qual das duas tarefas os dados permitem resolver melhor.

**Equipe:** Ana Beatriz de Sousa Colaço, Gabriel Pereira Albuquerque, Thiago Cavalcante da Silva e
Leonardo Coelho Martins.

## Principais resultados

| Tarefa | Melhor modelo | Resultado no teste | Referência simples |
| --- | --- | --- | --- |
| Classificação (6 tipos de resíduo) | Gradient Boosting | F1 macro 0,918 e acurácia de 95,8% | sempre "Domiciliar": F1 macro 0,085 |
| Regressão (peso líquido, t) | Random Forest | MAE 1,58 t e R² 0,81 | sempre a média: MAE 3,85 t |

Em relação à referência de cada tarefa, a classificação reduziu o erro em 94% e a regressão em 59%
(`reports/tables/s5_comparacao_tarefas.csv`).

## Dados

Fonte: Portal de Dados Abertos da Prefeitura de Fortaleza, arquivos `rs-2022.csv`, `rs-2023.csv` e
`rs-2024.csv`, com 788.525 pesagens no total. Os arquivos não estão no repositório: baixe e coloque
em `data/raw/`. O código aceita tanto o formato do portal (ponto e vírgula, CP1252) quanto o de um
arquivo salvo de novo numa planilha (vírgula, UTF-8).

Depois do pré-processamento sobram **710.515 pesagens** e 6 classes desbalanceadas:

| Classe | Participação |
| --- | --- |
| Domiciliar | 34,2% |
| Lixo especial urbano | 32,4% |
| Classe IIA (grandes geradores) | 13,0% |
| Poda e capina | 10,3% |
| Construção e entulho | 8,1% |
| Varrição | 1,9% |

Transbordo e Outros ficam fora da modelagem.

## Metodologia

**Pré-processamento (Sprint 2):**
- remoção de duplicatas e de pesagens inválidas;
- correção da codificação quebrada de 2024;
- remoção de valores extremos por classe (regra 3×IQR);
- atributos novos, como a carga por tara e o calendário;
- one-hot das categorias e padronização (z-score) ajustada só no treino.

Resultado: 96 atributos para a classificação e 100 para a regressão. Na regressão, o peso bruto, o
peso líquido e a carga por tara ficam de fora das entradas, porque entregariam a resposta.

**Protocolo de avaliação:**
- divisão 70/30 estratificada, com semente 42: 497.361 pesagens de treino e 213.154 de teste;
- busca de hiperparâmetros com validação cruzada de 5 folds numa amostra de 80 mil pesagens do
  treino;
- critério de escolha da classificação: **F1 macro**, que dá o mesmo peso às 6 classes;
- critério de escolha da regressão: **MAE**;
- peso de classe balanceado, porque Varrição tem 18 vezes menos pesagens que Domiciliar;
- o conjunto de teste é usado uma única vez, na avaliação final.

## Resultados da classificação

### Algoritmos individuais (Sprint 3)

| Modelo | F1 macro | Acurácia |
| --- | --- | --- |
| Árvore de decisão | **0,899** | 94,8% |
| Rede neural (MLP) | 0,893 | 94,3% |
| Regressão logística | 0,823 | 88,9% |
| SVM linear | 0,797 | 87,8% |
| Naive Bayes | 0,605 | 70,8% |
| KNN (amostra de 20 mil) | 0,836 | 91,5% |
| *Maioria da zona* | *0,379* | *56,1%* |
| *Sempre "Domiciliar"* | *0,085* | *34,2%* |

- O erro principal é confundir **Poda e capina com Varrição**: 13% da Poda vai para Varrição na rede
  neural.
- O modelo depende muito de *onde* e *de quem* coletou. A mesma rede, retreinada sem os atributos
  de lugar e de transportadora, cai de 0,893 para 0,642 de F1 macro.

### Comitês (Sprint 4)

| Família | Modelo | F1 macro | Acurácia | Treino (s) |
| --- | --- | --- | --- | --- |
| Homogêneo | **Gradient Boosting** | **0,918** | **95,8%** | 49 |
| Homogêneo | Random Forest | 0,912 | 95,6% | 82 |
| Homogêneo | Bagging de árvores | 0,901 | 95,0% | 127 |
| Homogêneo | AdaBoost | 0,900 | 94,4% | 833 |
| Homogêneo | Bagging de redes neurais | 0,887 | 94,1% | 332 |
| Heterogêneo | Stacking (RF + Gradient Boosting + rede) | 0,915 | 95,7% | 965 |
| Heterogêneo | Stacking (5 algoritmos) | 0,904 | 95,0% | – |
| Heterogêneo | Stacking (árvore + rede) | 0,903 | 95,0% | 314 |
| Heterogêneo | Votação suave (3 melhores) | 0,896 | 94,6% | – |
| Heterogêneo | Votação majoritária (3 melhores) | 0,890 | 94,3% | – |
| Heterogêneo | Votação majoritária (5 algoritmos) | 0,865 | 92,4% | – |

- **Recomendação: Gradient Boosting.** Tem o maior F1 macro e treina cerca de 20 vezes mais rápido
  que o melhor stacking, para um resultado praticamente igual.
- O bagging quase não melhorou a árvore: o erro dela era de viés, e quem ataca o viés é o boosting.
- O stacking venceu todas as votações porque aprende a pesar cada modelo. Na votação, o Naive Bayes,
  que é fraco, conta igual aos outros.
- A diversidade entre os modelos foi baixa. Árvore e rede erram juntas em 3,5% das pesagens, o que
  limita o ganho dos comitês heterogêneos.

## Resultados da regressão

| Modelo | MAE (t) | RMSE (t) | R² |
| --- | --- | --- | --- |
| **Random Forest** | **1,58** | **2,21** | **0,81** |
| Média (árvore + rede + Gradient Boosting) | 1,61 | 2,25 | 0,80 |
| Gradient Boosting | 1,61 | 2,25 | 0,80 |
| Árvore de decisão | 1,62 | 2,29 | 0,79 |
| Rede neural | 1,68 | 2,35 | 0,78 |
| Regressão linear (Ridge) | 2,11 | 2,89 | 0,67 |
| *Média do tipo de resíduo* | *2,93* | *3,87* | *0,40* |
| *Média geral* | *3,85* | *5,02* | *0,00* |

## Como rodar

Testado com Python 3.13 e as bibliotecas do `requirements.txt` (pandas, numpy, matplotlib, seaborn
e scikit-learn).

```bash
pip install -r requirements.txt
cd src
python sprint1_eda.py              # Sprint 1: análise exploratória
python sprint2_preprocessamento.py # Sprint 2: limpeza, treino/teste, codificação
python sprint3_modelos.py          # Sprint 3: algoritmos individuais
python sprint4_comites.py          # Sprint 4: comitês homogêneos e heterogêneos
python sprint5_regressao.py        # Regressão do peso líquido e comparação das tarefas
```

- Cada script grava tabelas em `reports/tables/` e figuras em `reports/figures/<sprint>/`.
- A Sprint 4 depende dos arquivos gerados pelas Sprints 2 e 3. Ela é a mais demorada: cerca de
  1 hora num computador pessoal.
- A regressão usa as bases `regressao_treino.csv.gz` e `regressao_teste.csv.gz` da Sprint 2, que
  têm exatamente as mesmas linhas de treino e teste da classificação. A comparação entre as tarefas
  usa também o `s4_metricas.csv`.
- **Não é preciso rodar nada para ver os resultados:** todas as tabelas e figuras já estão em
  `reports/`.
