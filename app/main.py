from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from app.config import settings
from app.database import engine
from app.models import Base
from app.routers import prompts, arena, evals, generator, science

app = FastAPI(
    title="PromptOps Backend — MindFlow",
    description="Plataforma interna para criação, versionamento, arena de testes e pipeline de evaluations com Quality Gate de 90%.",
    version="0.2.0"
)

# CORS liberado para o Hub frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def on_startup():
    """Garante que as tabelas e novas colunas do PostgreSQL dedicado existam ao iniciar."""
    from sqlalchemy import text
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(text("ALTER TABLE prompt_versions ADD COLUMN IF NOT EXISTS channel VARCHAR(50) DEFAULT 'whatsapp';"))
        await conn.execute(text("ALTER TABLE prompt_versions ADD COLUMN IF NOT EXISTS parent_version_id UUID;"))
        await conn.execute(text("ALTER TABLE prompt_versions ADD COLUMN IF NOT EXISTS round_number INTEGER;"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS channel VARCHAR(50) DEFAULT 'whatsapp';"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS created_by VARCHAR(255);"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS updated_by VARCHAR(255);"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS deleted_by VARCHAR(255);"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS deleted_at TIMESTAMPTZ;"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS updated_at TIMESTAMPTZ DEFAULT NOW();"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS is_refutation_case BOOLEAN DEFAULT FALSE;"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS is_anti_case BOOLEAN DEFAULT FALSE;"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS forbid_tool_call BOOLEAN DEFAULT FALSE;"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS expected_tool_args JSONB DEFAULT '{}'::jsonb;"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS forbidden_literal_ids JSONB DEFAULT '[]'::jsonb;"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS forbidden_symbolic_placeholders JSONB DEFAULT '[]'::jsonb;"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS required_text_terms JSONB DEFAULT '[]'::jsonb;"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS forbidden_text_terms JSONB DEFAULT '[]'::jsonb;"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS required_regex JSONB DEFAULT '[]'::jsonb;"))
        await conn.execute(text("ALTER TABLE prompt_eval_datasets ADD COLUMN IF NOT EXISTS forbidden_regex JSONB DEFAULT '[]'::jsonb;"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS run_scope VARCHAR(30) DEFAULT 'full_suite';"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS refutation_total INTEGER DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS refutation_passed INTEGER DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS anti_case_total INTEGER DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS anti_case_passed INTEGER DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS contamination_count INTEGER DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS is_contaminated BOOLEAN DEFAULT FALSE;"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS contamination_reason TEXT;"))
        await conn.execute(text("ALTER TABLE scientific_experiment_runs ADD COLUMN IF NOT EXISTS control_version_id UUID;"))
        await conn.execute(text("ALTER TABLE scientific_experiment_runs ADD COLUMN IF NOT EXISTS treatment_version_id UUID;"))
        await conn.execute(text("ALTER TABLE global_eval_cases ADD COLUMN IF NOT EXISTS required_text_terms JSONB DEFAULT '[]'::jsonb;"))
        await conn.execute(text("ALTER TABLE global_eval_cases ADD COLUMN IF NOT EXISTS forbidden_text_terms JSONB DEFAULT '[]'::jsonb;"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS client_id VARCHAR(100);"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS service_name VARCHAR(50) NOT NULL DEFAULT 'prompt_ops';"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS model VARCHAR(100);"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS judge_model VARCHAR(100);"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS agent_prompt_tokens INTEGER NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS agent_completion_tokens INTEGER NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS agent_cached_tokens INTEGER NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS agent_cost_usd NUMERIC(12, 8) NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS judge_prompt_tokens INTEGER NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS judge_completion_tokens INTEGER NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS judge_cached_tokens INTEGER NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS judge_cost_usd NUMERIC(12, 8) NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS prompt_tokens INTEGER NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS completion_tokens INTEGER NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS cached_tokens INTEGER NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_cases ADD COLUMN IF NOT EXISTS cost_usd NUMERIC(12, 8) NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS client_id VARCHAR(100);"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS service_name VARCHAR(50) NOT NULL DEFAULT 'prompt_ops';"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS model VARCHAR(100);"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS judge_model VARCHAR(100);"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS eval_temperature DOUBLE PRECISION;"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS prompt_tokens INTEGER NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS completion_tokens INTEGER NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS cached_tokens INTEGER NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS agent_cost_usd NUMERIC(12, 8) NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS judge_cost_usd NUMERIC(12, 8) NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE prompt_eval_runs ADD COLUMN IF NOT EXISTS cost_usd NUMERIC(12, 8) NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE scientific_experiment_runs ADD COLUMN IF NOT EXISTS client_id VARCHAR(100);"))
        await conn.execute(text("ALTER TABLE scientific_experiment_runs ADD COLUMN IF NOT EXISTS service_name VARCHAR(50) NOT NULL DEFAULT 'prompt_ops';"))
        await conn.execute(text("ALTER TABLE scientific_experiment_runs ADD COLUMN IF NOT EXISTS judge_model VARCHAR(100);"))
        await conn.execute(text("ALTER TABLE scientific_experiment_runs ADD COLUMN IF NOT EXISTS prompt_tokens INTEGER NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE scientific_experiment_runs ADD COLUMN IF NOT EXISTS completion_tokens INTEGER NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE scientific_experiment_runs ADD COLUMN IF NOT EXISTS cached_tokens INTEGER NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE scientific_experiment_runs ADD COLUMN IF NOT EXISTS control_cost_usd NUMERIC(12, 8) NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE scientific_experiment_runs ADD COLUMN IF NOT EXISTS treatment_cost_usd NUMERIC(12, 8) NOT NULL DEFAULT 0;"))
        await conn.execute(text("ALTER TABLE scientific_experiment_runs ADD COLUMN IF NOT EXISTS cost_usd NUMERIC(12, 8) NOT NULL DEFAULT 0;"))
    print("[PromptOps Startup] Tabelas e migrações do PostgreSQL dedicado concluídas.")

# Inclusão dos roteadores da API v1
app.include_router(prompts.router, prefix="/api/v1")
app.include_router(arena.router, prefix="/api/v1")
app.include_router(evals.router, prefix="/api/v1")
app.include_router(generator.router, prefix="/api/v1")
app.include_router(science.router, prefix="/api/v1")

# Servidor MCP Nativo (SSE) de Contexto, RAG Parent-Child e Diagnóstico Multi-Tenant
try:
    from app.services.context_mcp_service import prompt_ops_mcp
    app.mount("/mcp", prompt_ops_mcp.sse_app())
except Exception as mcp_mount_err:
    print(f"[PromptOps MCP Mount Warning] {mcp_mount_err}")

@app.get("/health", tags=["Health"])
@app.get("/health/live", tags=["Health"])
async def health_check():
    """Verificação de integridade do serviço."""
    return {
        "status": "healthy",
        "service": "prompt_ops",
        "environment": settings.ENVIRONMENT,
        "eval_threshold": settings.EVAL_APPROVAL_THRESHOLD
    }

@app.get("/health/ready", tags=["Health"])
async def health_ready():
    import asyncio
    from fastapi.responses import JSONResponse
    from arq import create_pool
    from arq.connections import RedisSettings
    import os
    try:
        raw_url = os.getenv("REDIS_URL", settings.REDIS_URL)
        redis = await asyncio.wait_for(create_pool(RedisSettings.from_dsn(raw_url)), timeout=2.0)
        await asyncio.wait_for(redis.ping(), timeout=2.0)
        hb = await asyncio.wait_for(redis.get("worker:heartbeat:prompt_ops"), timeout=2.0)
        await redis.close()
        if not hb:
            return JSONResponse(status_code=503, content={"status": "not_ready", "service": "prompt_ops", "reason": "worker_heartbeat_missing"})
        return {"status": "ready", "service": "prompt_ops", "worker_heartbeat": hb.decode() if isinstance(hb, bytes) else hb}
    except Exception as e:
        return JSONResponse(status_code=503, content={"status": "not_ready", "service": "prompt_ops", "error": str(e)})


async def _notify_sentinel(request, exc: Exception) -> None:
    try:
        import os
        import httpx
        from datetime import datetime, timezone
        sentinel_url = os.getenv("SENTINEL_URL", "https://sentinel-sentinel-api.bkpxmb.easypanel.host").rstrip("/")
        api_key = os.getenv("SENTINEL_API_KEY", os.getenv("WEBHOOK_API_KEY", ""))
        client_id = request.path_params.get("client_id") or request.query_params.get("client_id")
        payload = {
            "service": "prompt_ops",
            "endpoint": str(request.url.path),
            "client_id": str(client_id) if client_id else None,
            "error_type": type(exc).__name__,
            "error_message": str(exc)[:500],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        headers = {"x-api-key": api_key} if api_key else {}
        async with httpx.AsyncClient(timeout=2.5) as client:
            await client.post(f"{sentinel_url}/api/v1/alerts", json=payload, headers=headers)
    except Exception:
        pass


@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception):
    from fastapi.responses import JSONResponse
    await _notify_sentinel(request, exc)
    return JSONResponse(status_code=500, content={"detail": "Internal Server Error"})

@app.get("/", tags=["Root"])
async def root():
    return {
        "message": "MindFlow PromptOps API está online.",
        "docs": "/docs"
    }
