from datetime import datetime, timezone, timedelta
from unittest.mock import AsyncMock, MagicMock, patch
import json
import uuid
import pytest

from app.services.cost_service import calculate_openai_cost_usd, extract_usage_from_response
from app.services.llm_service import render_prompt_template
from app.services.eval_service import evaluate_single_turn_case


def test_render_prompt_template_freezes_reference_now_and_preserves_explicit_vars():
    ref = datetime(2026, 12, 23, 15, 30, 0, tzinfo=timezone(timedelta(hours=-3)))
    tpl = "Olá {nome}"
    r1 = render_prompt_template(tpl, {"nome": "Carlos"}, reference_now=ref)
    r2 = render_prompt_template(tpl, {"nome": "Carlos"}, reference_now=ref)
    assert r1 == r2
    assert "23/12/2026 15:30:00" in r1
    assert "Carlos" in r1

    r3 = render_prompt_template(tpl, {"nome": "Ana", "data_hora_atual": "01/01/2026 09:00:00"}, reference_now=ref)
    assert "01/01/2026 09:00:00" in r3


def test_cost_service_flex_discount_and_magicmock_guard():
    c_std = calculate_openai_cost_usd("gpt-4o", prompt_tokens=1_000_000, completion_tokens=0, cached_tokens=0)
    c_flex = calculate_openai_cost_usd("gpt-4o", prompt_tokens=1_000_000, completion_tokens=0, cached_tokens=0, service_tier="flex")
    assert c_std == 2.5
    assert c_flex == 1.25

    mock_resp = MagicMock()
    u = extract_usage_from_response(mock_resp, fallback_model="gpt-4o")
    assert u["model"] == "gpt-4o"
    assert isinstance(u["cost_usd"], float)


@pytest.mark.asyncio
async def test_evaluate_single_turn_short_circuits_before_mcp_and_judge():
    # Turno 1 chama tool errada -> deve abortar antes de execute_mcp_tool, second_resp e LLM Juiz
    tc = MagicMock()
    tc.id = "call_1"
    tc.function.name = "wrong_tool"
    tc.function.arguments = json.dumps({"phone": "+5548999999999"})

    choice = MagicMock()
    choice.message.content = ""
    choice.message.tool_calls = [tc]

    resp = MagicMock()
    resp.choices = [choice]
    resp.model = "gpt-4o-2024-08-06"
    resp.service_tier = "default"
    resp.usage.prompt_tokens = 1000
    resp.usage.completion_tokens = 20
    resp.usage.prompt_tokens_details.cached_tokens = 0

    mock_client = MagicMock()
    mock_client.chat.completions.create = AsyncMock(return_value=resp)

    with patch("app.services.llm_service.get_openai_client", return_value=mock_client), \
         patch("app.services.eval_service.get_openai_client", return_value=mock_client), \
         patch("app.services.mcp_service.execute_mcp_tool", new_callable=AsyncMock) as mock_mcp:
        res = await evaluate_single_turn_case(
            prompt_text="Sistema",
            model_name="gpt-4o",
            temperature=0.0,
            case_input={"user_message": "oi"},
            expected_criteria="Deve chamar getUserByPhone",
            requires_tool=True,
            expected_tool_name="getUserByPhone",
            preloaded_mcp=([], {}),
        )

    assert res["passed"] is False
    assert res["tool_called"] == "wrong_tool"
    assert res["tool_call_valid"] is False
    assert res["usage"]["judge_cost_usd"] == 0.0
    assert mock_client.chat.completions.create.await_count == 1
    assert mock_mcp.await_count == 0
