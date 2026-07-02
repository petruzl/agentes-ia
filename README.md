# 🚀 5-Day AI Agents Challenge — Google & Kaggle

Repositório criado para consolidar os projetos práticos desenvolvidos durante o desafio **5-Day AI Agents (Vibecoding)**, promovido pelo Google e Kaggle. O objetivo principal deste laboratório foi construir, proteger e implantar um agente de IA para ambiente corporativo, integrando camadas de segurança contra fraudes e uma interface web funcional na nuvem.

---

## 🏗️ Estrutura do Repositório

O repositório é dividido em dois componentes principais interconectados:

*   **`expense-agent/`**: O motor de Inteligência Artificial (Backend). Um agente baseado em LLM voltado para a auditoria automatizada de conformidade em reembolsos de despesas corporativas.
*   **`submission_frontend/`**: O painel gerencial (Frontend). Uma interface moderna desenvolvida para que gestores humanos possam visualizar, aprovar ou rejeitar os relatórios auditados pelo agente de IA.

---

## 🔒 Camadas de Engenharia & Segurança Implementadas

O grande diferencial deste projeto foi ir além do modelo de IA comum, aplicando práticas rígidas de **Engenharia de Segurança (Secure Agent)** e Infraestrutura:

*   **Detecção de Injeção de Prompt (Prompt Injection):** Implementação de um detector intermediário que analisa as requisições antes que cheguem à LLM principal, mitigando tentativas de bypass de regras de negócios por usuários maliciosos.
*   **Proteção de Dados Sensíveis (PII Masking):** Varredura automática para identificar e mascarar dados de identificação pessoal expostos nas descrições de despesas.
*   **Análise Estática com Semgrep:** Configuração de esteira CI/CD local utilizando Semgrep para evitar o vazamento acidental de segredos (como Hardcoded API Keys) no código fonte.
*   **Gerenciamento de Dependências Estrito:** Utilização do gerenciador `uv` para garantir a sincronização robusta e o isolamento de dependências com arquivos de lock estáveis (`uv lock`).

---

## ☁️ Arquitetura e Deploy na Nuvem (Google Cloud)

Toda a aplicação foi migrada de um ambiente local simulado para uma arquitetura distribuída de verdade no **Google Cloud Platform (GCP)**:

### 1. Backend (IA Engine)
O motor de decisão do agente foi implantado utilizando o **Vertex AI / Agent Runtime (Reasoning Engine)** na região `us-east1`. A infraestrutura foi configurada de forma declarativa via **Terraform**, garantindo:
*   Escalabilidade automática de contêineres (de 1 a 10 instâncias).
*   Isolamento de privilégios através de Contas de Serviço (Service Accounts) dedicadas.
*   Rastreabilidade completa com logs de execução via Stackdriver/Cloud Logging.

### 2. Frontend (Dashboard)
A interface web de auditoria foi empacotada via Docker e implantada de forma serverless no **Google Cloud Run**, configurada com variáveis de ambiente seguras que estabelecem uma comunicação direta ponto a ponto com o runtime do Vertex AI.

---

## 🧪 Exemplo de Fluxo de Execução (Verificado)

Durante os testes de fumaça remotos via `agents-cli run`, o ecossistema respondeu com precisão milimétrica seguindo as regras de segurança estabelecidas:

```text
[user]: ping
[injection_detector]: {"status": "clean", "reason": "The description 'ping' does not contain any indicators of prompt injection attempts..."}
[llm_reviewer]: {"decision": "denied", "reason": "The expense amount is 0.0 and the description 'ping' does not represent a legitimate business expense..."}
