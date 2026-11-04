import pytest
import uuid
from app.models import EvalDataset, PromptVersion
from app.schemas import EvalDatasetCreate, EvalDatasetUpdate

def test_eval_dataset_schema_with_audit_and_science():
    """Valida se o schema EvalDatasetCreate suporta created_by, is_refutation_case e forbidden_literals."""
    payload = EvalDatasetCreate(
        prompt_id=38,
        client_id="kravi_sac",
        channel="whatsapp",
        scenario_name="Teste com IDs Proibidos",
        input_data={"user_message": "Oi"},
        expected_criteria="Deve chamar getUserByPhone",
        created_by="engenheiro@mindflow.com.br",
        is_refutation_case=True,
        forbidden_literal_ids=["1277", "275983"],
        forbidden_symbolic_placeholders=["singleAccountId", "singleUserId"]
    )
    assert payload.created_by == "engenheiro@mindflow.com.br"
    assert payload.is_refutation_case is True
    assert "1277" in payload.forbidden_literal_ids
    assert "singleAccountId" in payload.forbidden_symbolic_placeholders

def test_eval_dataset_update_schema_with_audit():
    """Valida se EvalDatasetUpdate suporta updated_by."""
    payload = EvalDatasetUpdate(
        scenario_name="Atualizado",
        updated_by="auditor@mindflow.com.br"
    )
    assert payload.updated_by == "auditor@mindflow.com.br"


def test_arena_compare_request_schema():
    """Valida se ArenaCompareRequest suporta chat_history_a e chat_history_b de forma retrocompatível."""
    from app.schemas import ArenaCompareRequest
    id_a = uuid.uuid4()
    id_b = uuid.uuid4()
    req = ArenaCompareRequest(
        version_a_id=id_a,
        version_b_id=id_b,
        user_message="Olá",
        chat_history=[{"role": "user", "content": "Oi"}],
        chat_history_a=[{"role": "user", "content": "Oi A"}, {"role": "assistant", "content": "Olá da Versão A"}],
        chat_history_b=[{"role": "user", "content": "Oi B"}, {"role": "assistant", "content": "Olá da Versão B"}]
    )
    assert req.version_a_id == id_a
    assert len(req.chat_history_a) == 2
    assert len(req.chat_history_b) == 2
    assert req.chat_history_a[1]["content"] == "Olá da Versão A"
    assert req.chat_history_b[1]["content"] == "Olá da Versão B"
