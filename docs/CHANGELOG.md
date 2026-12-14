# Changelog - prompt_ops


## [2026-12-14] - Padroniza��o de Health Checks (/health/live, /health/ready) e Heartbeat ARQ
- **O que mudou:**
  - Adicionados endpoints padronizados `GET /health/live` e `GET /health/ready` na API FastAPI.
  - Nos servi�os com Worker ARQ, adicionado `cron_job` a cada 30s gravando `worker:heartbeat:<service>` no Redis (TTL 90s).
- **Motivo:** Permitir monitoramento profundo de APIs, Redis e Workers ARQ pelo `mindflow_sentinel`.
- **Usu�rio:** Ryan Ferrari (via Antigravity).

## [2026-12-14] - Correção de estouro de contexto (BadRequestError / 500) em POST /api/v1/evals/run
- **O que mudou:**
  - pp/services/llm_service.py: Adicionado _truncate_chat_history (limite de 40 turnos e orçamento de 120.000 caracteres, preservando pares 	ool_calls/	ool) e truncamento de retornos de tools MCP em 20.000 caracteres.
  - pp/services/eval_service.py: Limitado chat_history_summary do LLM Juiz aos últimos 30 turnos (2.000 chars por mensagem) e adicionado tratamento de openai.BadRequestError na inferência e no Juiz.
  - pp/routers/evals.py: Adicionado 	ry/except em un_evaluations_batch para marcar EvalRun.status = "failed" em caso de erro e retornar 400 para BadRequestError em vez de 500 genérico.
- **Motivo:** Evitar erro 500 Internal Server Error quando casos de eval possuem histórico longo excedendo o limite de contexto do modelo.
- **Usuário:** Ryan Ferrari (via Antigravity).

## [2026-12-14] - Observabilidade Sentinela e Healthcheck Real
- **O que mudou:** Adicionado global exception handler (_notify_sentinel) e timeout de 2s nas checagens do /health/ready.
- **Motivo:** Garantir notificação imediata ao Sentinela em erros 500 de entrada e detecção real de indisponibilidade do Redis.
- **Usuário:** Ryan (via Antigravity)

