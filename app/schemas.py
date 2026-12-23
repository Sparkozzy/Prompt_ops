from pydantic import BaseModel, Field
from typing import Optional, Dict, Any, List
from datetime import datetime
from uuid import UUID


# ============================================================
# Schemas: Versões de Prompt
# ============================================================
class PromptVersionBase(BaseModel):
    prompt_id: int
    client_id: str
    client_name: Optional[str] = None
    channel: str = "whatsapp"
    version_label: str
    prompt_text: str
    model_name: str = "gpt-4o"
    temperature: float = 0.7
    commit_message: Optional[str] = None
    parent_version_id: Optional[UUID] = None
    round_number: Optional[int] = None


class PromptVersionCreate(PromptVersionBase):
    author_email: str


class PromptCreateRequest(BaseModel):
    client_name: str
    prompt_name: Optional[str] = "atendimento_geral"
    channel: str = "whatsapp"
    prompt_text: Optional[str] = ""
    author_email: Optional[str] = "admin@mindflow.ai"
    client_id: Optional[str] = None


class PromptCreateResponse(BaseModel):
    id: int
    created_at: Optional[str] = None
    client_name: str = Field(..., alias="Nome do cliente")
    prompt_name: Optional[str] = Field(None, alias="Pormpt_Name")
    channel: str
    prompt_text: str = Field(..., alias="Prompt_Text")
    channels: List[str] = Field(default_factory=list)

    class Config:
        populate_by_name = True


class PromptVersionRead(PromptVersionBase):
    id: UUID
    status: str
    author_email: str
    eval_score: Optional[float] = None
    created_at: datetime
    updated_at: datetime
    published_at: Optional[datetime] = None

    class Config:
        from_attributes = True


# ============================================================
# Schemas: Arena de Testes (Playground A/B)
# ============================================================
class ArenaSingleTestRequest(BaseModel):
    version_id: UUID
    user_message: str
    variables: Dict[str, Any] = Field(default_factory=dict)
    chat_history: List[Dict[str, Any]] = Field(default_factory=list)


class ArenaCompareRequest(BaseModel):
    version_a_id: UUID
    version_b_id: UUID
    user_message: str
    variables: Dict[str, Any] = Field(default_factory=dict)
    chat_history: List[Dict[str, Any]] = Field(default_factory=list)
    chat_history_a: Optional[List[Dict[str, Any]]] = None
    chat_history_b: Optional[List[Dict[str, Any]]] = None


class ToolCallDetail(BaseModel):
    tool_name: str
    input_payload: Dict[str, Any]
    output_payload: Optional[Dict[str, Any]] = None
    latency_ms: int
    status: str


class ArenaTurnResponse(BaseModel):
    version_id: UUID
    version_label: str
    assistant_message: str
    tool_calls: List[ToolCallDetail] = Field(default_factory=list)
    tokens_input: int = 0
    tokens_output: int = 0
    latency_ms: int = 0


# ============================================================
# Schemas: Datasets e Casos de Avaliação
# ============================================================
class EvalDatasetCreate(BaseModel):
    prompt_id: int
    client_id: str
    channel: str = "whatsapp"
    scenario_name: str
    test_type: str = "single_turn"  # single_turn ou multi_turn
    input_data: Dict[str, Any]
    expected_criteria: str
    requires_tool: bool = False
    expected_tool_name: Optional[str] = None
    created_by: Optional[str] = None
    is_refutation_case: bool = False
    is_anti_case: bool = False
    forbid_tool_call: bool = False
    expected_tool_args: Dict[str, Any] = Field(default_factory=dict)
    forbidden_literal_ids: List[str] = Field(default_factory=list)
    forbidden_symbolic_placeholders: List[str] = Field(default_factory=list)
    required_text_terms: List[str] = Field(default_factory=list)
    forbidden_text_terms: List[str] = Field(default_factory=list)
    required_regex: List[str] = Field(default_factory=list)
    forbidden_regex: List[str] = Field(default_factory=list)


class EvalDatasetUpdate(BaseModel):
    scenario_name: Optional[str] = None
    channel: Optional[str] = None
    input_data: Optional[Dict[str, Any]] = None
    expected_criteria: Optional[str] = None
    requires_tool: Optional[bool] = None
    expected_tool_name: Optional[str] = None
    is_active: Optional[bool] = None
    updated_by: Optional[str] = None
    is_refutation_case: Optional[bool] = None
    is_anti_case: Optional[bool] = None
    forbid_tool_call: Optional[bool] = None
    expected_tool_args: Optional[Dict[str, Any]] = None
    forbidden_literal_ids: Optional[List[str]] = None
    forbidden_symbolic_placeholders: Optional[List[str]] = None
    required_text_terms: Optional[List[str]] = None
    forbidden_text_terms: Optional[List[str]] = None
    required_regex: Optional[List[str]] = None
    forbidden_regex: Optional[List[str]] = None
    human_approved: bool = False
    change_reason: Optional[str] = None


class EvalDatasetDelete(BaseModel):
    deleted_by: str


class EvalDatasetRead(EvalDatasetCreate):
    id: UUID
    is_active: bool
    created_by: Optional[str] = None
    updated_by: Optional[str] = None
    created_at: datetime
    updated_at: Optional[datetime] = None

    class Config:
        from_attributes = True


# ============================================================
# Schemas: Execução de Evals e Quality Gate
# ============================================================
class EvalRunTrigger(BaseModel):
    version_id: UUID
    triggered_by: str = "manual"  # manual, pre_publish ou targeted
    dataset_ids: Optional[List[UUID]] = None
    stop_on_gate_failure: bool = True
    eval_temperature: Optional[float] = None
    service_tier: Optional[str] = None
    concurrency: int = Field(default=4, ge=1, le=8)


class EvalCaseResultRead(BaseModel):
    dataset_id: UUID
    passed: bool
    generated_response: str
    judge_reasoning: str
    tool_called: Optional[str] = None
    tool_call_valid: Optional[bool] = None
    is_contaminated: Optional[bool] = False
    contamination_reason: Optional[str] = None
    execution_time_ms: int

    class Config:
        from_attributes = True


class EvalRunDetailRead(BaseModel):
    id: UUID
    version_id: UUID
    prompt_id: int
    status: str
    run_scope: Optional[str] = "full_suite"
    total_cases: int
    passed_cases: int
    approval_rate: float
    refutation_total: Optional[int] = 0
    refutation_passed: Optional[int] = 0
    anti_case_total: Optional[int] = 0
    anti_case_passed: Optional[int] = 0
    contamination_count: Optional[int] = 0
    triggered_by: str
    started_at: datetime
    completed_at: Optional[datetime] = None
    cases: List[EvalCaseResultRead] = Field(default_factory=list)

    class Config:
        from_attributes = True


# ============================================================
# Schemas: Publicação em Produção e Rollback
# ============================================================
class PromptPublishRequest(BaseModel):
    version_id: UUID
    author_email: str
    is_rollback: bool = False
    applied_feedback_ids: List[str] = Field(default_factory=list)
    target_feedback_client_id: Optional[str] = None
    target_feedback_client_name: Optional[str] = None


class PromptPublishResponse(BaseModel):
    success: bool
    message: str
    prompt_id: int
    version_label: str
    approval_rate: Optional[float] = None
    published_at: datetime
    is_rollback: bool = False
    applied_feedbacks_count: int = 0


class PromptRollbackRequest(BaseModel):
    prompt_id: int
    target_version_id: UUID
    author_email: str


# ============================================================
# Schemas: Agente Gerador de Prompt Corporativo (Autoaprendizado + Context MCP)
# ============================================================
class GeneratorToolConsulted(BaseModel):
    tool_name: str
    label: str
    summary: str
    arguments: Optional[Dict[str, Any]] = None
    output: Optional[Any] = None


class PromptAttachment(BaseModel):
    name: str
    type: str  # 'image' ou 'document'
    mime_type: Optional[str] = None
    data_url: Optional[str] = None  # data:image/png;base64,...
    text_content: Optional[str] = None  # Para documentos de texto/pdf extraídos no client ou server


class MetaGeneratorRequest(BaseModel):
    current_prompt: str
    instruction: str
    chat_history: List[Dict[str, str]] = Field(default_factory=list)
    attachments: Optional[List[PromptAttachment]] = Field(default_factory=list)
    failing_examples: Optional[List[Dict[str, Any]]] = None
    active_memory_xml: Optional[str] = None
    prompt_id: Optional[int] = None
    client_id: Optional[str] = None
    channel: Optional[str] = "whatsapp"
    version_id: Optional[UUID] = None
    arena_history: Optional[Dict[str, List[Dict[str, Any]]]] = None


class CopilotActionProposal(BaseModel):
    action_type: str = "apply_round"  # "apply_round" ou "run_evals"
    label: str
    round_number: int = 1
    hypothesis_id: Optional[str] = None
    instruction: str


class MetaGeneratorResponse(BaseModel):
    suggested_prompt: str
    prompt_modified: bool = False
    diff_unified: str  # Diff estilo git (linhas + e -)
    explanation: str
    audit_report: Optional[Dict[str, Any]] = None
    updated_active_memory_xml: Optional[str] = None
    tools_consulted: List[GeneratorToolConsulted] = Field(default_factory=list)
    action_proposals: List[CopilotActionProposal] = Field(default_factory=list)


# ============================================================
# Schemas: Ciência Reprodutível de Prompts (M-SPEM v2 — Salvaguardas S1 a S9)
# ============================================================
class ScientificHypothesisCreate(BaseModel):
    hypothesis_id: str = Field(..., description="ID da Hipótese Geral iniciando com 'G-' (ex: G-PRIOR)")
    legacy_ids: List[str] = Field(default_factory=list)
    failure_mode_id: str = Field(..., description="Modo de falha da taxonomia (FM-01 a FM-07)")
    title: str
    general_statement: str
    scope_conditions: str
    mechanism: Optional[str] = None
    risky_prediction: Optional[str] = None
    anti_cases_requirement: Optional[str] = None
    created_by: str = "antigravity_agent"


class PreregistrationCreateRequest(BaseModel):
    hypothesis_id: str
    round_mode: str = Field(..., description="'CREATE' ou 'APPLY' (1 Rodada = 1 ΔP = 1 Hipótese)")
    failure_mode_id: str
    domain_id: str
    prompt_id: Optional[int] = None
    channel: str = "whatsapp"
    delta_p_description: str
    model_name: str = "gpt-4o"
    production_temperature: float = 0.7
    k_samples: int = 3
    cases: List[Dict[str, Any]]
    created_by: str = "antigravity_agent"


class ExperimentRunStartRequest(BaseModel):
    prereg_sha256: str
    hypothesis_id: str
    round_mode: str = "APPLY"
    domain_id: str
    prompt_id: Optional[int] = None
    channel: str = "whatsapp"
    model_name: str = "gpt-4o"
    temperature: float = 0.7
    run_id: Optional[str] = None


class PairedCaseOutcomeItem(BaseModel):
    case_id: str
    is_anti_case: bool = False
    k_samples: int = 1
    control_passes: int = 0
    treatment_passes: int = 0
    treatment_contamination_a: int = 0
    treatment_contamination_b: int = 0


class ExperimentRunCompleteRequest(BaseModel):
    run_id: str
    prereg_sha256: str
    hypothesis_id: str
    round_mode: str = "APPLY"
    domain_id: str
    prompt_id: Optional[int] = None
    channel: str = "whatsapp"
    model_name: str = "gpt-4o"
    temperature: float = 0.7
    k_samples: int = 1
    control_prompt_sha256: Optional[str] = None
    treatment_prompt_sha256: Optional[str] = None
    paired_outcomes: List[PairedCaseOutcomeItem]
    notes: Optional[str] = None
    raw_manifest: Optional[Dict[str, Any]] = None


class PromptVersionHypothesisCreate(BaseModel):
    version_id: UUID
    prompt_id: int
    channel: str = "whatsapp"
    hypothesis_id: str
    round_mode: str = "APPLY"
    delta_p_summary: str
    prereg_sha256: str
    run_id: str
    author_email: str = "antigravity_agent"


class ExecutePairedExperimentRequest(BaseModel):
    prereg_sha256: str
    control_version_id: UUID
    treatment_version_id: UUID
    dataset_ids: Optional[List[UUID]] = None
    k_samples: Optional[int] = None
    delta_p_summary: Optional[str] = None
    author_email: str = "antigravity@mindflow-ia.com"
    is_new_prompt_creation: bool = False
    lower_tier_run_id: Optional[str] = None
    reuse_control_baseline: bool = False
    eval_temperature: Optional[float] = None


class GlobalEvalCaseCreate(BaseModel):
    failure_mode_id: str
    hypothesis_id: Optional[str] = None
    channel: str = "whatsapp"
    scenario_name: str
    is_anti_case: bool = False
    is_refutation_case: bool = True
    input_data: Dict[str, Any]
    expected_criteria: str
    expected_tool_name: Optional[str] = None
    expected_tool_args: Dict[str, Any] = Field(default_factory=dict)
    forbid_tool_call: bool = False
    forbidden_literal_ids: List[str] = Field(default_factory=list)
    forbidden_symbolic_placeholders: List[str] = Field(default_factory=list)
    required_text_terms: List[str] = Field(default_factory=list)
    forbidden_text_terms: List[str] = Field(default_factory=list)
    created_by: str = "red_team_refuter"


