import uuid
from datetime import datetime, timezone
from sqlalchemy import (
    Column, String, Text, Float, Integer, Boolean, DateTime, ForeignKey, BigInteger, JSON, UniqueConstraint
)
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import declarative_base, relationship

Base = declarative_base()

# Use JSONB on PostgreSQL and fallback to generic JSON on SQLite for unit tests
JSONType = JSON().with_variant(JSONB(), "postgresql")


def get_utc_now():
    return datetime.now(timezone.utc)


class PromptVersion(Base):
    """Armazena versões, branches e histórico de alterações dos prompts."""
    __tablename__ = "prompt_versions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prompt_id = Column(BigInteger, nullable=False, index=True)  # ID do prompt na tabela oficial Prompts
    client_id = Column(String(100), nullable=False, index=True)
    client_name = Column(String(255), nullable=True)
    channel = Column(String(50), default="whatsapp", nullable=False, index=True)  # whatsapp, ligacao, fup, instagram
    version_label = Column(String(50), nullable=False)  # ex: v1.0.0, v1.1.0-draft
    prompt_text = Column(Text, nullable=False)
    model_name = Column(String(100), default="gpt-4o")
    temperature = Column(Float, default=0.7)
    status = Column(String(50), default="draft", index=True)  # draft, in_testing, approved, published, archived
    commit_message = Column(Text, nullable=True)
    author_email = Column(String(255), nullable=False)
    eval_score = Column(Float, nullable=True)  # Último score obtido na suíte completa (0.0 a 1.0)
    parent_version_id = Column(UUID(as_uuid=True), nullable=True, index=True)
    round_number = Column(Integer, nullable=True)
    
    created_at = Column(DateTime(timezone=True), default=get_utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=get_utc_now, onupdate=get_utc_now, nullable=False)
    published_at = Column(DateTime(timezone=True), nullable=True)

    eval_runs = relationship("EvalRun", back_populates="version", cascade="all, delete-orphan")


class EvalDataset(Base):
    """Casos de teste dedicados por cliente/prompt para avaliação contínua."""
    __tablename__ = "prompt_eval_datasets"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prompt_id = Column(BigInteger, nullable=False, index=True)
    client_id = Column(String(100), nullable=False, index=True)
    channel = Column(String(50), default="whatsapp", nullable=False, index=True)  # whatsapp, ligacao, fup, instagram
    scenario_name = Column(String(255), nullable=False)
    test_type = Column(String(50), default="single_turn")  # single_turn, multi_turn
    input_data = Column(JSONType, nullable=False)  # {"user_message": "...", "variables": {...}} ou {"dialog_turns": [...]}
    expected_criteria = Column(Text, nullable=False)  # Rubrica de aceitação
    requires_tool = Column(Boolean, default=False)
    expected_tool_name = Column(String(100), nullable=True)
    is_active = Column(Boolean, default=True, index=True)

    # Campos de Auditoria e Tracing de Usuário
    created_by = Column(String(255), nullable=True)
    updated_by = Column(String(255), nullable=True)
    deleted_by = Column(String(255), nullable=True)
    deleted_at = Column(DateTime(timezone=True), nullable=True)

    # Campos de Governança Científica (Prompt Science M-SPEM v2)
    is_refutation_case = Column(Boolean, default=False, index=True)
    is_anti_case = Column(Boolean, default=False, index=True)
    forbid_tool_call = Column(Boolean, default=False)
    expected_tool_args = Column(JSONType, default=dict)
    forbidden_literal_ids = Column(JSONType, default=list)
    forbidden_symbolic_placeholders = Column(JSONType, default=list)
    required_text_terms = Column(JSONType, default=list)
    forbidden_text_terms = Column(JSONType, default=list)
    required_regex = Column(JSONType, default=list)
    forbidden_regex = Column(JSONType, default=list)
    
    created_at = Column(DateTime(timezone=True), default=get_utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=get_utc_now, onupdate=get_utc_now, nullable=False)


class EvalRun(Base):
    """Registro mestre de execução de baterias de avaliação."""
    __tablename__ = "prompt_eval_runs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    version_id = Column(UUID(as_uuid=True), ForeignKey("prompt_versions.id"), nullable=False, index=True)
    prompt_id = Column(BigInteger, nullable=False, index=True)
    status = Column(String(50), default="queued", index=True)  # queued, running, completed, failed
    total_cases = Column(Integer, default=0)
    passed_cases = Column(Integer, default=0)
    approval_rate = Column(Float, default=0.0)  # 0.0 a 1.0
    run_scope = Column(String(30), default="full_suite", nullable=False, index=True)  # full_suite ou targeted
    refutation_total = Column(Integer, default=0)
    refutation_passed = Column(Integer, default=0)
    anti_case_total = Column(Integer, default=0)
    anti_case_passed = Column(Integer, default=0)
    contamination_count = Column(Integer, default=0)
    triggered_by = Column(String(50), default="manual")  # manual, pre_publish, targeted
    client_id = Column(String(100), nullable=True, index=True)
    service_name = Column(String(50), default="prompt_ops", nullable=False)
    model = Column(String(100), nullable=True)
    judge_model = Column(String(100), nullable=True)
    eval_temperature = Column(Float, nullable=True)
    prompt_tokens = Column(Integer, default=0, nullable=False)
    completion_tokens = Column(Integer, default=0, nullable=False)
    cached_tokens = Column(Integer, default=0, nullable=False)
    agent_cost_usd = Column(Float, default=0.0, nullable=False)
    judge_cost_usd = Column(Float, default=0.0, nullable=False)
    cost_usd = Column(Float, default=0.0, nullable=False)
    started_at = Column(DateTime(timezone=True), default=get_utc_now, nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)

    version = relationship("PromptVersion", back_populates="eval_runs")
    cases = relationship("EvalCaseResult", back_populates="run", cascade="all, delete-orphan")


class EvalCaseResult(Base):
    """Resultado detalhado de cada caso de teste executado dentro de uma EvalRun."""
    __tablename__ = "prompt_eval_cases"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id = Column(UUID(as_uuid=True), ForeignKey("prompt_eval_runs.id"), nullable=False, index=True)
    dataset_id = Column(UUID(as_uuid=True), ForeignKey("prompt_eval_datasets.id"), nullable=False)
    passed = Column(Boolean, nullable=False)
    generated_response = Column(Text, nullable=False)
    judge_reasoning = Column(Text, nullable=False)
    tool_called = Column(String(100), nullable=True)
    tool_call_valid = Column(Boolean, nullable=True)
    is_contaminated = Column(Boolean, default=False)
    contamination_reason = Column(Text, nullable=True)
    execution_time_ms = Column(Integer, default=0)
    client_id = Column(String(100), nullable=True)
    service_name = Column(String(50), default="prompt_ops", nullable=False)
    model = Column(String(100), nullable=True)
    judge_model = Column(String(100), nullable=True)
    agent_prompt_tokens = Column(Integer, default=0, nullable=False)
    agent_completion_tokens = Column(Integer, default=0, nullable=False)
    agent_cached_tokens = Column(Integer, default=0, nullable=False)
    agent_cost_usd = Column(Float, default=0.0, nullable=False)
    judge_prompt_tokens = Column(Integer, default=0, nullable=False)
    judge_completion_tokens = Column(Integer, default=0, nullable=False)
    judge_cached_tokens = Column(Integer, default=0, nullable=False)
    judge_cost_usd = Column(Float, default=0.0, nullable=False)
    prompt_tokens = Column(Integer, default=0, nullable=False)
    completion_tokens = Column(Integer, default=0, nullable=False)
    cached_tokens = Column(Integer, default=0, nullable=False)
    cost_usd = Column(Float, default=0.0, nullable=False)

    run = relationship("EvalRun", back_populates="cases")


class ToolExecutionLog(Base):
    """Log de auditoria das ferramentas reais (MCP) executadas durante testes."""
    __tablename__ = "tool_execution_logs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    version_id = Column(UUID(as_uuid=True), nullable=True, index=True)
    mcp_server_url = Column(String(500), nullable=False)
    tool_name = Column(String(100), nullable=False, index=True)
    input_payload = Column(JSONType, nullable=False)
    output_payload = Column(JSONType, nullable=True)
    status = Column(String(50), default="success")  # success, error
    latency_ms = Column(Integer, default=0)
    created_at = Column(DateTime(timezone=True), default=get_utc_now, nullable=False)


class MetaGeneratorConfig(Base):
    """Configuração e versionamento do agente Gerador de Prompts."""
    __tablename__ = "meta_generator_configs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    version_label = Column(String(50), nullable=False)
    system_prompt = Column(Text, nullable=False)
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime(timezone=True), default=get_utc_now, nullable=False)


class RagParentPrompt(Base):
    """
    Documento Pai (Parent) no RAG Parent-Child de Prompts.
    Chave única composta por (prompt_id, channel). Quando substituído no /publish,
    todos os seus RagChildChunk anteriores são removidos em cascata (ON DELETE CASCADE).
    """
    __tablename__ = "rag_parent_prompts"
    __table_args__ = (
        UniqueConstraint("prompt_id", "channel", name="uq_rag_parent_prompt_channel"),
    )

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prompt_id = Column(BigInteger, nullable=False, index=True)
    client_id = Column(String(100), nullable=False, index=True)
    client_name = Column(String(255), nullable=True)
    prompt_name = Column(String(255), nullable=True)
    channel = Column(String(50), default="whatsapp", nullable=False, index=True)
    version_label = Column(String(50), nullable=True)
    eval_score = Column(Float, nullable=True)
    content_hash = Column(String(64), nullable=False)
    full_prompt_text = Column(Text, nullable=False)
    metadata_json = Column(JSONType, default=dict)
    created_at = Column(DateTime(timezone=True), default=get_utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=get_utc_now, onupdate=get_utc_now, nullable=False)

    children = relationship(
        "RagChildChunk",
        back_populates="parent",
        cascade="all, delete-orphan",
        passive_deletes=True
    )


class RagChildChunk(Base):
    """
    Bloco Filho (Child Chunk) modular extraído de um RagParentPrompt.
    Representa seções semânticas (<GlobalSettings>, <variaveis>, <persona>, <ferramentas_MCP>, <few_shot_declarado>, etc.).
    """
    __tablename__ = "rag_child_chunks"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    parent_id = Column(
        UUID(as_uuid=True),
        ForeignKey("rag_parent_prompts.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    prompt_id = Column(BigInteger, nullable=False, index=True)
    channel = Column(String(50), nullable=False, index=True)
    section_tag = Column(String(100), nullable=False, index=True)
    chunk_index = Column(Integer, default=0, nullable=False)
    chunk_text = Column(Text, nullable=False)
    embedding = Column(JSONType, nullable=True)  # Lista de floats (1536 dims text-embedding-3-small)
    created_at = Column(DateTime(timezone=True), default=get_utc_now, nullable=False)

    parent = relationship("RagParentPrompt", back_populates="children")


class PromptEngineeringDoc(Base):
    """
    Fonte Única da Verdade (Single Source of Truth) para documentos vivos de Engenharia de Prompts
    e Hipóteses Científicas compartilhados em tempo real entre o Agente Antigravity e o Agente PromptOps.
    """
    __tablename__ = "prompt_engineering_docs"

    doc_key = Column(String(100), primary_key=True)  # prompt_hypotheses_ledger, active_memory_xml, canonical_prompt_anatomy, supabase_data_guide
    title = Column(String(255), nullable=False)
    content = Column(Text, nullable=False)
    version = Column(Integer, default=1, nullable=False)
    updated_by = Column(String(255), default="system_seed", nullable=False)
    change_summary = Column(Text, nullable=True)
    updated_at = Column(DateTime(timezone=True), default=get_utc_now, onupdate=get_utc_now, nullable=False)


# ============================================================================
# Modelos de Governança Científica Perene (M-SPEM v2 — Salvaguardas S1 a S9)
# ============================================================================

class FailureMode(Base):
    """Taxonomia oficial de Modos de Falha cognitivos/operacionais (FM-01 a FM-07)."""
    __tablename__ = "failure_modes"

    failure_mode_id = Column(String(50), primary_key=True)
    name = Column(String(255), nullable=False)
    description = Column(Text, nullable=False)
    created_at = Column(DateTime(timezone=True), default=get_utc_now, nullable=False)


class ScientificHypothesis(Base):
    """
    Hipóteses Gerais (Nível 2 — G-*), livres de nomes de clientes/tools.
    Salvaguarda S3: Não armazena placar editável; o placar é calculado de `hypothesis_events`.
    """
    __tablename__ = "scientific_hypotheses"

    hypothesis_id = Column(String(100), primary_key=True)
    legacy_ids = Column(JSONType, default=list)
    failure_mode_id = Column(String(50), nullable=False, index=True)
    title = Column(String(255), nullable=False)
    general_statement = Column(Text, nullable=False)
    scope_conditions = Column(Text, nullable=False)
    mechanism = Column(Text, nullable=True)
    risky_prediction = Column(Text, nullable=True)
    anti_cases_requirement = Column(Text, nullable=True)
    created_by = Column(String(255), default="system_seed", nullable=False)
    created_at = Column(DateTime(timezone=True), default=get_utc_now, nullable=False)
    updated_at = Column(DateTime(timezone=True), default=get_utc_now, onupdate=get_utc_now, nullable=False)


class ExperimentPreregistration(Base):
    """
    Salvaguarda S1 e S5: Pré-registro congelado com hash SHA-256 antes da execução de uma rodada.
    """
    __tablename__ = "experiment_preregistrations"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prereg_sha256 = Column(String(64), unique=True, nullable=False, index=True)
    hypothesis_id = Column(String(100), nullable=False, index=True)
    round_mode = Column(String(20), nullable=False)
    failure_mode_id = Column(String(50), nullable=False, index=True)
    domain_id = Column(String(100), nullable=False, index=True)
    prompt_id = Column(BigInteger, nullable=True, index=True)
    channel = Column(String(50), default="whatsapp", nullable=False)
    delta_p_description = Column(Text, nullable=False)
    model_name = Column(String(100), default="gpt-4o", nullable=False)
    production_temperature = Column(Float, default=0.7, nullable=False)
    k_samples = Column(Integer, default=3, nullable=False)
    cases_json = Column(JSONType, nullable=False)
    created_by = Column(String(255), default="antigravity_agent", nullable=False)
    frozen_at = Column(DateTime(timezone=True), default=get_utc_now, nullable=False)


class ScientificExperimentRun(Base):
    """
    Salvaguardas S6 e S7: Execução experimental com manifesto de reprodutibilidade e status 'started'.
    """
    __tablename__ = "scientific_experiment_runs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    run_id = Column(String(100), unique=True, nullable=False, index=True)
    prereg_sha256 = Column(String(64), nullable=False, index=True)
    hypothesis_id = Column(String(100), nullable=False, index=True)
    round_mode = Column(String(20), nullable=False)
    domain_id = Column(String(100), nullable=False, index=True)
    prompt_id = Column(BigInteger, nullable=True, index=True)
    channel = Column(String(50), default="whatsapp", nullable=False)
    model_name = Column(String(100), default="gpt-4o", nullable=False)
    temperature = Column(Float, default=0.7, nullable=False)
    status = Column(String(50), default="started", nullable=False, index=True)
    control_version_id = Column(UUID(as_uuid=True), nullable=True, index=True)
    treatment_version_id = Column(UUID(as_uuid=True), nullable=True, index=True)
    control_prompt_sha256 = Column(String(64), nullable=True)
    treatment_prompt_sha256 = Column(String(64), nullable=True)
    stats_json = Column(JSONType, nullable=True)
    manifest_json = Column(JSONType, nullable=True)
    client_id = Column(String(100), nullable=True, index=True)
    service_name = Column(String(50), default="prompt_ops", nullable=False)
    judge_model = Column(String(100), nullable=True)
    prompt_tokens = Column(Integer, default=0, nullable=False)
    completion_tokens = Column(Integer, default=0, nullable=False)
    cached_tokens = Column(Integer, default=0, nullable=False)
    control_cost_usd = Column(Float, default=0.0, nullable=False)
    treatment_cost_usd = Column(Float, default=0.0, nullable=False)
    cost_usd = Column(Float, default=0.0, nullable=False)
    started_at = Column(DateTime(timezone=True), default=get_utc_now, nullable=False)
    completed_at = Column(DateTime(timezone=True), nullable=True)


class HypothesisEvent(Base):
    """
    Salvaguarda S3: Log append-only de eventos científicos (replicações pareadas, auditorias).
    """
    __tablename__ = "hypothesis_events"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    event_id = Column(String(100), unique=True, nullable=False, index=True)
    event_type = Column(String(50), nullable=False, index=True)
    hypothesis_id = Column(String(100), nullable=True, index=True)
    run_id = Column(String(100), nullable=True, index=True)
    prereg_sha256 = Column(String(64), nullable=True)
    round_mode = Column(String(20), nullable=True)
    domain_id = Column(String(100), nullable=True, index=True)
    prompt_id = Column(BigInteger, nullable=True, index=True)
    channel = Column(String(50), nullable=True)
    model_name = Column(String(100), nullable=True, index=True)
    temperature = Column(Float, nullable=True)
    n_cases = Column(Integer, default=0)
    k_samples = Column(Integer, default=1)
    control_pass_rate = Column(Float, nullable=True)
    treatment_pass_rate = Column(Float, nullable=True)
    anti_case_regressions = Column(Integer, default=0)
    contamination_type_a = Column(Integer, default=0)
    contamination_type_b = Column(Integer, default=0)
    mcnemar_p = Column(Float, nullable=True)
    posterior_prob_treatment_better = Column(Float, nullable=True)
    verdict = Column(String(50), nullable=True)
    score_delta = Column(Integer, default=0, nullable=False)
    evidence_ref = Column(Text, nullable=True)
    notes = Column(Text, nullable=True)
    created_at = Column(DateTime(timezone=True), default=get_utc_now, nullable=False)


class PromptVersionHypothesis(Base):
    """
    Proveniência Científica: Vincula cada versão de prompt às hipóteses/teorias gerais (G-*).
    """
    __tablename__ = "prompt_version_hypotheses"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    version_id = Column(UUID(as_uuid=True), ForeignKey("prompt_versions.id", ondelete="CASCADE"), nullable=True, index=True)
    prompt_id = Column(BigInteger, nullable=False, index=True)
    channel = Column(String(50), default="whatsapp", nullable=False, index=True)
    hypothesis_id = Column(String(100), nullable=False, index=True)
    round_mode = Column(String(20), default="APPLY", nullable=False)
    delta_p_summary = Column(Text, nullable=False)
    prereg_sha256 = Column(String(64), nullable=True)
    run_id = Column(String(100), nullable=True)
    author_email = Column(String(255), default="antigravity_agent", nullable=False)
    created_at = Column(DateTime(timezone=True), default=get_utc_now, nullable=False)


class GlobalEvalCase(Base):
    """
    Biblioteca transversal de Casos de Refutação e Anti-Casos indexada por Modo de Falha (FM-*).
    """
    __tablename__ = "global_eval_cases"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    failure_mode_id = Column(String(50), nullable=False, index=True)
    hypothesis_id = Column(String(100), nullable=True, index=True)
    channel = Column(String(50), default="whatsapp", nullable=False, index=True)
    scenario_name = Column(String(255), nullable=False)
    is_anti_case = Column(Boolean, default=False, index=True)
    is_refutation_case = Column(Boolean, default=True, index=True)
    input_data = Column(JSONType, nullable=False)
    expected_criteria = Column(Text, nullable=False)
    expected_tool_name = Column(String(100), nullable=True)
    expected_tool_args = Column(JSONType, default=dict)
    forbid_tool_call = Column(Boolean, default=False)
    forbidden_literal_ids = Column(JSONType, default=list)
    forbidden_symbolic_placeholders = Column(JSONType, default=list)
    required_text_terms = Column(JSONType, default=list)
    forbidden_text_terms = Column(JSONType, default=list)
    created_by = Column(String(255), default="red_team_refuter", nullable=False)
    created_at = Column(DateTime(timezone=True), default=get_utc_now, nullable=False)


