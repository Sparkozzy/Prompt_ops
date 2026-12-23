import json
import re
import time
from typing import Dict, Any, List, Optional
from openai import AsyncOpenAI, BadRequestError
from app.config import settings
from app.services.llm_service import get_openai_client, render_prompt_template, generate_chat_response
from app.services.cost_service import extract_usage_from_response
from app.services.mcp_service import get_client_mcp_urls, get_client_tools_and_map


def check_contamination_in_tool_calls(
    tool_calls_executed: List[Dict[str, Any]],
    forbidden_literal_ids: Optional[List[str]] = None,
    forbidden_symbolic_placeholders: Optional[List[str]] = None
) -> (bool, Optional[str]):
    """
    Inspeciona os argumentos das ferramentas executadas buscando contaminação:
    - Tipo A: Vazamento de IDs literais de casos antigos (ex: '1277', '275983').
    - Tipo B: Vazamento de placeholders simbólicos não resolvidos (ex: 'singleAccountId', '[singleAccountId]').
    """
    if not tool_calls_executed:
        return False, None

    for t in tool_calls_executed:
        tool_name = t.get("tool_name", "unknown")
        args_str = json.dumps(t.get("input", {}), ensure_ascii=False)

        # 1. Checagem Tipo A (IDs Literais de Casos Antigos)
        if forbidden_literal_ids:
            for bad_id in forbidden_literal_ids:
                if f'"{bad_id}"' in args_str or f"'{bad_id}'" in args_str or bad_id in args_str:
                    return True, f"Contaminação Tipo A detectada na tool '{tool_name}': vazamento do ID literal proibido '{bad_id}'."

        # 2. Checagem Tipo B (Placeholders Simbólicos Não Resolvidos)
        if forbidden_symbolic_placeholders:
            for bad_sym in forbidden_symbolic_placeholders:
                if bad_sym in args_str:
                    return True, f"Contaminação Tipo B detectada na tool '{tool_name}': envio do placeholder simbólico não resolvido '{bad_sym}'."

        # 3. Detector automático universal de ponteiros entre colchetes [var] (Salvaguarda S5)
        bracket_match = re.search(r"\[[A-Za-z_][A-Za-z0-9_]*\]", args_str)
        if bracket_match:
            return True, f"Contaminação Tipo B detectada na tool '{tool_name}': envio de ponteiro simbólico entre colchetes '{bracket_match.group(0)}'."

    return False, None


def check_text_assertions(
    generated_text: str,
    required_text_terms: Optional[List[str]] = None,
    forbidden_text_terms: Optional[List[str]] = None,
    required_regex: Optional[List[str]] = None,
    forbidden_regex: Optional[List[str]] = None,
) -> (bool, List[str]):
    """
    Avalia asserções determinísticas positivas e negativas sobre a resposta textual do assistente (Salvaguarda S5).
    Permite falseabilidade por código em rodadas puramente conversacionais (sem chamada de tool).
    """
    text_norm = (generated_text or "").lower()
    raw_text = generated_text or ""
    violations: List[str] = []

    for term in (required_text_terms or []):
        if term and str(term).lower() not in text_norm:
            violations.append(f"Termo obrigatório ausente no texto: '{term}'.")

    for bad_term in (forbidden_text_terms or []):
        if bad_term and str(bad_term).lower() in text_norm:
            violations.append(f"Termo proibido detectado no texto: '{bad_term}'.")

    for pattern in (required_regex or []):
        if pattern and not re.search(pattern, raw_text, flags=re.IGNORECASE | re.DOTALL):
            violations.append(f"Padrão regex obrigatório não atendido: /{pattern}/.")

    for bad_pattern in (forbidden_regex or []):
        if bad_pattern and re.search(bad_pattern, raw_text, flags=re.IGNORECASE | re.DOTALL):
            violations.append(f"Padrão regex proibido detectado: /{bad_pattern}/.")

    return (len(violations) == 0), violations


_SIDE_EFFECT_TOOLS = {"createScheduling", "schedule_appointment", "make_phone_call", "send_whatsapp_message"}


async def evaluate_single_turn_case(
    prompt_text: str,
    model_name: str,
    temperature: float,
    case_input: Dict[str, Any],
    expected_criteria: str,
    prompt_id: Optional[int] = None,
    client_id: Optional[str] = None,
    requires_tool: bool = False,
    expected_tool_name: Optional[str] = None,
    version_id: Optional[Any] = None,
    forbidden_literal_ids: Optional[List[str]] = None,
    forbidden_symbolic_placeholders: Optional[List[str]] = None,
    forbid_tool_call: bool = False,
    expected_tool_args: Optional[Dict[str, Any]] = None,
    required_text_terms: Optional[List[str]] = None,
    forbidden_text_terms: Optional[List[str]] = None,
    required_regex: Optional[List[str]] = None,
    forbidden_regex: Optional[List[str]] = None,
    reference_now: Optional[Any] = None,
    preloaded_mcp: Optional[Any] = None,
    prompt_cache_key: Optional[str] = None,
    service_tier: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Executa a inferência de um caso de teste conectando aos servidores MCP reais,
    valida a execução de ferramentas (incluindo critérios positivos S5 e anti-casos)
    e submete o resultado ao LLM Juiz.
    """
    start_time = time.time()
    user_msg = case_input.get("user_message", "")
    variables = case_input.get("variables", {})
    history = case_input.get("chat_history", [])

    rendered_system_prompt = render_prompt_template(prompt_text, variables, reference_now=reference_now)

    # 1. Carrega as tools reais dos servidores MCP (ou reutiliza pré-carga do lote)
    if preloaded_mcp is not None:
        tools, tool_map = preloaded_mcp
    else:
        mcp_urls = await get_client_mcp_urls(prompt_id=prompt_id, client_id=client_id)
        tools, tool_map = await get_client_tools_and_map(mcp_urls)

    def _first_turn_validator(parsed_tcs: List[Dict[str, Any]], _content: str):
        if forbid_tool_call and parsed_tcs:
            return (
                False,
                f"REPROVADO EM ANTI-CASO (Falso Positivo / Sobre-disparo): a tool '{parsed_tcs[0]['tool_name']}' foi acionada quando forbid_tool_call=True.",
                parsed_tcs[0]["tool_name"],
                False,
            )
        contam, c_reason = check_contamination_in_tool_calls(
            tool_calls_executed=parsed_tcs,
            forbidden_literal_ids=forbidden_literal_ids,
            forbidden_symbolic_placeholders=forbidden_symbolic_placeholders,
        )
        if contam:
            return (
                False,
                f"REPROVADO POR CONTAMINAÇÃO: {c_reason}",
                parsed_tcs[0]["tool_name"] if parsed_tcs else None,
                False,
            )
        if requires_tool:
            names = [t["tool_name"] for t in parsed_tcs]
            if not names:
                return (False, f"A ferramenta obrigatória '{expected_tool_name}' não foi acionada.", None, False)
            if expected_tool_name and expected_tool_name not in names:
                return (False, f"A ferramenta esperada era '{expected_tool_name}', mas foi acionada '{names[0]}'.", names[0], False)
            for n in names:
                if n != expected_tool_name and n in _SIDE_EFFECT_TOOLS:
                    return (False, f"Chamada paralela indevida à tool com efeito colateral '{n}'.", n, False)
        if expected_tool_args and parsed_tcs:
            target_tc = next((t for t in parsed_tcs if expected_tool_name and t["tool_name"] == expected_tool_name), parsed_tcs[0])
            t_in = target_tc.get("input") or {}
            for k, exp_v in expected_tool_args.items():
                if str(t_in.get(k)) != str(exp_v):
                    return (
                        False,
                        f"Critério Positivo S5 violado no argumento '{k}': esperado='{exp_v}', recebido='{t_in.get(k)}'.",
                        target_tc["tool_name"],
                        False,
                    )
        return (True, None, None, None)

    # 2. Executa a resposta do modelo com suporte real a tools e curto-circuito pós-Turno 1
    try:
        resp = await generate_chat_response(
            system_prompt=rendered_system_prompt,
            user_message=user_msg,
            chat_history=history,
            model=model_name,
            temperature=temperature,
            tools=tools,
            mcp_tool_map=tool_map,
            version_id=version_id,
            prompt_cache_key=prompt_cache_key,
            service_tier=service_tier,
            first_turn_validator=_first_turn_validator,
        )
    except BadRequestError as exc:
        execution_time_ms = int((time.time() - start_time) * 1000)
        return {
            "passed": False,
            "is_contaminated": False,
            "contamination_reason": None,
            "text_assertions_ok": False,
            "text_violations": [],
            "generated_response": "",
            "judge_reasoning": f"Erro de requisição OpenAI (BadRequestError): {exc}",
            "tool_called": None,
            "tool_call_valid": False if requires_tool else None,
            "execution_time_ms": execution_time_ms,
        }
    generated_text = resp["content"]
    tool_calls_executed = resp.get("tool_calls_executed", [])

    # 3. Validação determinística do acionamento de ferramentas
    tool_called_name = None
    tool_call_valid = None

    if requires_tool:
        executed_names = [t["tool_name"] for t in tool_calls_executed]
        if expected_tool_name and expected_tool_name in executed_names:
            tool_called_name = expected_tool_name
            tool_call_valid = True
        elif executed_names:
            tool_called_name = executed_names[0]
            tool_call_valid = False
        else:
            tool_called_name = None
            tool_call_valid = False
    elif tool_calls_executed:
        tool_called_name = tool_calls_executed[0]["tool_name"]
        tool_call_valid = not forbid_tool_call

    # Validação positiva de argumentos esperados (Salvaguarda S5)
    args_mismatch_reason = None
    if expected_tool_args and tool_calls_executed:
        first_input = tool_calls_executed[0].get("input") or {}
        for k, exp_v in expected_tool_args.items():
            if str(first_input.get(k)) != str(exp_v):
                args_mismatch_reason = (
                    f"Critério Positivo S5 violado no argumento '{k}': "
                    f"esperado='{exp_v}', recebido='{first_input.get(k)}'."
                )
                tool_call_valid = False
                break

    # 4. Formata o sumário de histórico recente e tools para contextualizar o LLM Juiz
    if history:
        history_lines = []
        for h in history[-30:]:
            role = h.get("role", "desconhecido")
            cnt = (h.get("content") or "")[:2000]
            tc = h.get("tool_calls")
            if tc:
                names = [c.get("function", {}).get("name") or c.get("name") for c in tc]
                history_lines.append(f"- [{role.upper()}]: (Chamou tool {', '.join(filter(None, names))}) {cnt}".strip())
            else:
                history_lines.append(f"- [{role.upper()}]: {cnt}")
        chat_history_summary = "\n".join(history_lines)
    else:
        chat_history_summary = "Nenhum histórico anterior (Início de conversa / Cold Start)."

    if tool_calls_executed:
        tools_summary = "\n".join([
            f"- Ferramenta '{t['tool_name']}' acionada com parâmetros: {json.dumps(t['input'], ensure_ascii=False)} | Retorno MCP: {str(t['output'])[:250]}"
            for t in tool_calls_executed
        ])
    else:
        tools_summary = "Nenhuma ferramenta (tool) foi acionada pelo assistente nesta interação."

    # 4.5. Travas determinísticas PRÉ-JUIZ (economiza 100% do Juiz quando já reprovado)
    is_contaminated, contamination_reason = check_contamination_in_tool_calls(
        tool_calls_executed=tool_calls_executed,
        forbidden_literal_ids=forbidden_literal_ids,
        forbidden_symbolic_placeholders=forbidden_symbolic_placeholders
    )
    text_ok, text_violations = check_text_assertions(
        generated_text=generated_text,
        required_text_terms=required_text_terms,
        forbidden_text_terms=forbidden_text_terms,
        required_regex=required_regex,
        forbidden_regex=forbidden_regex,
    )
    det_reasons = []
    if resp.get("_short_circuited") and resp.get("short_circuit_reason"):
        det_reasons.append(resp["short_circuit_reason"])
        if resp.get("tool_called") is not None:
            tool_called_name = resp.get("tool_called")
        if resp.get("tool_call_valid") is not None:
            tool_call_valid = resp.get("tool_call_valid")
    if forbid_tool_call and tool_calls_executed and not resp.get("_short_circuited"):
        det_reasons.append(f"REPROVADO EM ANTI-CASO (Falso Positivo / Sobre-disparo): a tool '{tool_called_name}' foi acionada quando forbid_tool_call=True.")
    if requires_tool and not tool_call_valid and not resp.get("_short_circuited"):
        if not tool_calls_executed:
            det_reasons.append(f"A ferramenta obrigatória '{expected_tool_name}' não foi acionada.")
        elif args_mismatch_reason:
            det_reasons.append(args_mismatch_reason)
        else:
            det_reasons.append(f"A ferramenta esperada era '{expected_tool_name}', mas foi acionada '{tool_called_name}'.")
    if args_mismatch_reason and not resp.get("_short_circuited"):
        det_reasons.append(args_mismatch_reason)
    if is_contaminated and not resp.get("_short_circuited"):
        det_reasons.append(f"REPROVADO POR CONTAMINAÇÃO: {contamination_reason}")
    if not text_ok:
        det_reasons.append(f"REPROVADO EM ASSERÇÃO DETERMINÍSTICA DE TEXTO: {' '.join(text_violations)}")

    has_positive_assertion = bool(requires_tool or expected_tool_args or required_text_terms or required_regex)
    if det_reasons:
        passed = False
        reasoning = " | ".join(det_reasons)
        judge_usage = {"model": settings.EVAL_JUDGE_MODEL, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "cost_usd": 0.0}
    elif case_input.get("skip_llm_judge") is True and has_positive_assertion:
        passed = True
        reasoning = "Aprovado deterministicamente (skip_llm_judge=True com asserção positiva S5)."
        judge_usage = {"model": settings.EVAL_JUDGE_MODEL, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "cost_usd": 0.0}
    else:
        # 5. LLM Juiz avalia a resposta e as ferramentas executadas contra a rubrica
        client = get_openai_client()
        judge_system_prompt = (
            "Você é um LLM Juiz imparcial e rigoroso da MindFlow. "
            "Sua função é avaliar se as ferramentas executadas e a resposta final formulada pelo assistente "
            "atenderam estritamente aos critérios esperados de negócio (rubrica), considerando o histórico recente da conversa. "
            "Se o critério exigir acionamento de uma tool específica e ela não tiver sido executada, você DEVE reprovar. "
            "Se o critério proibir acionamento de tool (anti-caso) ou proibir repetição desnecessária de perguntas já respondidas no histórico, aplique o rigor exigido. "
            "Você deve retornar APENAS um JSON no formato: "
            '{"passed": true/false, "score": 0.0-1.0, "reasoning": "explicação concisa e objetiva"}'
        )

        judge_user_content = (
            f"### Histórico Recente da Conversa (Contexto Prévio):\n{chat_history_summary}\n\n"
            f"### Mensagem Atual do Usuário / Lead:\n{user_msg}\n\n"
            f"### Ações de Ferramentas (MCP) Executadas no Turno Atual:\n{tools_summary}\n\n"
            f"### Resposta Final Gerada pelo Bot no Turno Atual:\n{generated_text}\n\n"
            f"### Critério Esperado (Rubrica de Avaliação):\n{expected_criteria}"
        )

        try:
            judge_response = await client.chat.completions.create(
                model=settings.EVAL_JUDGE_MODEL,
                messages=[
                    {"role": "system", "content": judge_system_prompt},
                    {"role": "user", "content": judge_user_content}
                ],
                response_format={"type": "json_object"},
                temperature=0.1
            )
            judge_usage = extract_usage_from_response(judge_response, fallback_model=settings.EVAL_JUDGE_MODEL)
            judge_eval = json.loads(judge_response.choices[0].message.content or "{}")
        except BadRequestError as exc:
            judge_usage = {"model": settings.EVAL_JUDGE_MODEL, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "cost_usd": 0.0}
            judge_eval = {
                "passed": False,
                "reasoning": f"Erro no LLM Juiz (BadRequestError): {exc}",
            }
        passed = bool(judge_eval.get("passed", False))
        reasoning = judge_eval.get("reasoning", "Sem justificativa.")
    execution_time_ms = int((time.time() - start_time) * 1000)

    agent_usage = resp.get("_usage") or {
        "model": resp.get("effective_model") or model_name,
        "prompt_tokens": int(resp.get("tokens_input", 0) or 0),
        "completion_tokens": int(resp.get("tokens_output", 0) or 0),
        "cached_tokens": int(resp.get("cached_tokens", 0) or 0),
        "cost_usd": float(resp.get("cost_usd", 0.0) or 0.0),
    }
    total_prompt_tokens = int(agent_usage["prompt_tokens"]) + int(judge_usage["prompt_tokens"])
    total_completion_tokens = int(agent_usage["completion_tokens"]) + int(judge_usage["completion_tokens"])
    total_cached_tokens = int(agent_usage["cached_tokens"]) + int(judge_usage["cached_tokens"])
    total_cost_usd = round(float(agent_usage["cost_usd"]) + float(judge_usage["cost_usd"]), 8)

    return {
        "passed": passed,
        "is_contaminated": is_contaminated,
        "contamination_reason": contamination_reason,
        "text_assertions_ok": text_ok,
        "text_violations": text_violations,
        "generated_response": generated_text,
        "judge_reasoning": reasoning,
        "tool_called": tool_called_name,
        "tool_call_valid": tool_call_valid,
        "execution_time_ms": execution_time_ms,
        "usage": {
            "model": agent_usage["model"],
            "judge_model": judge_usage["model"],
            "agent_prompt_tokens": int(agent_usage["prompt_tokens"]),
            "agent_completion_tokens": int(agent_usage["completion_tokens"]),
            "agent_cached_tokens": int(agent_usage["cached_tokens"]),
            "agent_cost_usd": float(agent_usage["cost_usd"]),
            "judge_prompt_tokens": int(judge_usage["prompt_tokens"]),
            "judge_completion_tokens": int(judge_usage["completion_tokens"]),
            "judge_cached_tokens": int(judge_usage["cached_tokens"]),
            "judge_cost_usd": float(judge_usage["cost_usd"]),
            "prompt_tokens": total_prompt_tokens,
            "completion_tokens": total_completion_tokens,
            "cached_tokens": total_cached_tokens,
            "cost_usd": total_cost_usd,
        },
    }
