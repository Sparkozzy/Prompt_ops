import math
from datetime import datetime
import asyncio
from typing import List, Optional
from uuid import UUID
from fastapi import APIRouter, Depends, HTTPException, Query
from openai import BadRequestError
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc
from app.config import settings
from app.database import get_db_session
from app.models import EvalDataset, EvalRun, EvalCaseResult, PromptVersion, get_utc_now
from app.schemas import EvalDatasetCreate, EvalDatasetUpdate, EvalDatasetRead, EvalRunTrigger, EvalRunDetailRead
from app.services.eval_service import evaluate_single_turn_case
from app.services.cost_service import record_ledger_usage_async


def _get_batch_reference_now() -> datetime:
    try:
        from zoneinfo import ZoneInfo
        return datetime.now(ZoneInfo("America/Sao_Paulo")).replace(second=0, microsecond=0)
    except Exception:
        try:
            import pytz
            return datetime.now(pytz.timezone("America/Sao_Paulo")).replace(second=0, microsecond=0)
        except Exception:
            from datetime import timezone, timedelta
            return datetime.now(timezone(timedelta(hours=-3))).replace(second=0, microsecond=0)

router = APIRouter(prefix="/evals", tags=["Evaluations"])

@router.post("/datasets", response_model=EvalDatasetRead)
async def create_eval_dataset_case(
    payload: EvalDatasetCreate,
    session: AsyncSession = Depends(get_db_session)
):
    """Cria um caso de teste no dataset dedicado ao cliente/prompt com tracing de usuário."""
    item = EvalDataset(
        prompt_id=payload.prompt_id,
        client_id=payload.client_id,
        channel=payload.channel or "whatsapp",
        scenario_name=payload.scenario_name,
        test_type=payload.test_type,
        input_data=payload.input_data,
        expected_criteria=payload.expected_criteria,
        requires_tool=payload.requires_tool,
        expected_tool_name=payload.expected_tool_name,
        created_by=payload.created_by,
        is_refutation_case=payload.is_refutation_case,
        is_anti_case=payload.is_anti_case,
        forbid_tool_call=payload.forbid_tool_call,
        expected_tool_args=payload.expected_tool_args,
        forbidden_literal_ids=payload.forbidden_literal_ids,
        forbidden_symbolic_placeholders=payload.forbidden_symbolic_placeholders,
        required_text_terms=payload.required_text_terms,
        forbidden_text_terms=payload.forbidden_text_terms,
        required_regex=payload.required_regex,
        forbidden_regex=payload.forbidden_regex,
        is_active=True,
        created_at=get_utc_now()
    )
    session.add(item)
    await session.commit()
    await session.refresh(item)
    return item

@router.get("/datasets", response_model=List[EvalDatasetRead])
async def list_eval_datasets(
    prompt_id: Optional[int] = Query(None),
    client_id: Optional[str] = Query(None),
    channel: Optional[str] = Query(None),
    session: AsyncSession = Depends(get_db_session)
):
    """Lista todos os casos de teste ativos para um prompt/cliente."""
    stmt = select(EvalDataset).where(EvalDataset.is_active == True).order_by(desc(EvalDataset.created_at))
    if prompt_id is not None:
        stmt = stmt.where(EvalDataset.prompt_id == prompt_id)
    if client_id is not None:
        stmt = stmt.where(EvalDataset.client_id == client_id)
    if channel is not None:
        stmt = stmt.where(EvalDataset.channel == channel)
    res = await session.execute(stmt)
    return res.scalars().all()

@router.post("/run", response_model=EvalRunDetailRead)
async def run_evaluations_batch(
    payload: EvalRunTrigger,
    session: AsyncSession = Depends(get_db_session)
):
    """
    Executa bateria de avaliações para uma versão de prompt:
    - Se `dataset_ids` for informado (`run_scope="targeted"`): executa apenas os casos selecionados
      para validação rápida de rodada (NÃO sobrescreve `eval_score` global nem aprova a versão).
    - Se `dataset_ids` for omitido (`run_scope="full_suite"`): executa toda a suíte ativa do prompt/canal
      e atualiza `eval_score` e métricas de refutação/contaminação na versão.
    """
    stmt_v = select(PromptVersion).where(PromptVersion.id == payload.version_id)
    res_v = await session.execute(stmt_v)
    version = res_v.scalar_one_or_none()
    if not version:
        raise HTTPException(status_code=404, detail="Versão não encontrada.")

    is_targeted = bool(payload.dataset_ids and len(payload.dataset_ids) > 0)
    run_scope = "targeted" if is_targeted else "full_suite"

    if is_targeted:
        stmt_d = select(EvalDataset).where(
            EvalDataset.prompt_id == version.prompt_id,
            EvalDataset.is_active == True,
            EvalDataset.id.in_(payload.dataset_ids),
        )
        res_d = await session.execute(stmt_d)
        cases = res_d.scalars().all()
        if not cases:
            raise HTTPException(
                status_code=404,
                detail="Nenhum caso de teste ativo encontrado para os dataset_ids informados neste prompt.",
            )
    else:
        stmt_d = select(EvalDataset).where(
            EvalDataset.prompt_id == version.prompt_id,
            EvalDataset.is_active == True
        )
        if hasattr(version, "channel") and version.channel:
            stmt_d = stmt_d.where(EvalDataset.channel == version.channel)

        res_d = await session.execute(stmt_d)
        cases = res_d.scalars().all()

        if not cases:
            stmt_fallback = select(EvalDataset).where(
                EvalDataset.prompt_id == version.prompt_id,
                EvalDataset.is_active == True
            )
            res_fb = await session.execute(stmt_fallback)
            cases = res_fb.scalars().all()

        if not cases:
            raise HTTPException(status_code=400, detail="Nenhum caso de teste ativo cadastrado para este prompt.")

    eff_temp = payload.eval_temperature if payload.eval_temperature is not None else version.temperature
    run = EvalRun(
        version_id=version.id,
        prompt_id=version.prompt_id,
        client_id=str(version.client_id) if version.client_id else None,
        service_name="prompt_ops",
        model=version.model_name,
        eval_temperature=eff_temp,
        status="running",
        run_scope=run_scope,
        total_cases=len(cases),
        passed_cases=0,
        approval_rate=0.0,
        triggered_by=payload.triggered_by,
        started_at=get_utc_now()
    )
    session.add(run)
    await session.commit()
    await session.refresh(run)

    passed_count = 0
    refutation_total = 0
    refutation_passed = 0
    anti_case_total = 0
    anti_case_passed = 0
    contamination_count = 0
    total_prompt_tok = 0
    total_comp_tok = 0
    total_cached_tok = 0
    total_agent_cost = 0.0
    total_judge_cost = 0.0
    eff_model_seen = version.model_name
    eff_judge_seen = None

    try:
        from app.services.mcp_service import get_client_mcp_urls, get_client_tools_and_map
        batch_ref_now = _get_batch_reference_now()
        mcp_urls = await get_client_mcp_urls(prompt_id=version.prompt_id, client_id=version.client_id)
        preloaded_mcp = await get_client_tools_and_map(mcp_urls)
        cache_key = f"promptops:v:{version.id}"

        ordered_cases = list(cases)
        if run_scope == "full_suite":
            ordered_cases.sort(key=lambda item: (0 if (getattr(item, "is_refutation_case", False) or getattr(item, "is_anti_case", False)) else 1, item.created_at))

        max_allowed_failures = len(ordered_cases) - math.ceil(settings.EVAL_APPROVAL_THRESHOLD * len(ordered_cases))
        evaluated_count = 0
        early_stopped = False

        async def _eval_one(c):
            return c, await evaluate_single_turn_case(
                prompt_text=version.prompt_text,
                model_name=version.model_name,
                temperature=eff_temp,
                case_input=c.input_data,
                expected_criteria=c.expected_criteria,
                prompt_id=version.prompt_id,
                client_id=version.client_id,
                requires_tool=c.requires_tool,
                expected_tool_name=c.expected_tool_name,
                version_id=version.id,
                forbidden_literal_ids=getattr(c, "forbidden_literal_ids", None) or [],
                forbidden_symbolic_placeholders=getattr(c, "forbidden_symbolic_placeholders", None) or [],
                forbid_tool_call=bool(getattr(c, "forbid_tool_call", False)),
                expected_tool_args=getattr(c, "expected_tool_args", None) or {},
                required_text_terms=getattr(c, "required_text_terms", None) or [],
                forbidden_text_terms=getattr(c, "forbidden_text_terms", None) or [],
                required_regex=getattr(c, "required_regex", None) or [],
                forbidden_regex=getattr(c, "forbidden_regex", None) or [],
                reference_now=batch_ref_now,
                preloaded_mcp=preloaded_mcp,
                prompt_cache_key=cache_key,
                service_tier=payload.service_tier,
            )

        waves = []
        if ordered_cases:
            waves.append([ordered_cases[0]])  # Warm-up do Prompt Cache
            conc = max(1, min(8, int(payload.concurrency or 4)))
            for i in range(1, len(ordered_cases), conc):
                waves.append(ordered_cases[i:i + conc])

        for wave in waves:
            results = await asyncio.gather(*[_eval_one(c) for c in wave])
            for c, eval_result in results:
                evaluated_count += 1
                case_passed = bool(eval_result["passed"])
                is_contam = bool(eval_result.get("is_contaminated", False))
                if case_passed:
                    passed_count += 1
                if is_contam:
                    contamination_count += 1
                if getattr(c, "is_refutation_case", False):
                    refutation_total += 1
                    if case_passed:
                        refutation_passed += 1
                if getattr(c, "is_anti_case", False):
                    anti_case_total += 1
                    if case_passed:
                        anti_case_passed += 1

                u = eval_result.get("usage") or {}
                total_prompt_tok += int(u.get("prompt_tokens", 0) or 0)
                total_comp_tok += int(u.get("completion_tokens", 0) or 0)
                total_cached_tok += int(u.get("cached_tokens", 0) or 0)
                total_agent_cost += float(u.get("agent_cost_usd", 0.0) or 0.0)
                total_judge_cost += float(u.get("judge_cost_usd", 0.0) or 0.0)
                if u.get("model"):
                    eff_model_seen = u["model"]
                if u.get("judge_model"):
                    eff_judge_seen = u["judge_model"]

                case_item = EvalCaseResult(
                    run_id=run.id,
                    dataset_id=c.id,
                    passed=case_passed,
                    generated_response=eval_result["generated_response"],
                    judge_reasoning=eval_result["judge_reasoning"],
                    tool_called=eval_result.get("tool_called"),
                    tool_call_valid=eval_result.get("tool_call_valid"),
                    is_contaminated=is_contam,
                    contamination_reason=eval_result.get("contamination_reason"),
                    execution_time_ms=eval_result["execution_time_ms"],
                    client_id=str(version.client_id) if version.client_id else None,
                    service_name="prompt_ops",
                    model=u.get("model"),
                    judge_model=u.get("judge_model"),
                    agent_prompt_tokens=int(u.get("agent_prompt_tokens", 0) or 0),
                    agent_completion_tokens=int(u.get("agent_completion_tokens", 0) or 0),
                    agent_cached_tokens=int(u.get("agent_cached_tokens", 0) or 0),
                    agent_cost_usd=float(u.get("agent_cost_usd", 0.0) or 0.0),
                    judge_prompt_tokens=int(u.get("judge_prompt_tokens", 0) or 0),
                    judge_completion_tokens=int(u.get("judge_completion_tokens", 0) or 0),
                    judge_cached_tokens=int(u.get("judge_cached_tokens", 0) or 0),
                    judge_cost_usd=float(u.get("judge_cost_usd", 0.0) or 0.0),
                    prompt_tokens=int(u.get("prompt_tokens", 0) or 0),
                    completion_tokens=int(u.get("completion_tokens", 0) or 0),
                    cached_tokens=int(u.get("cached_tokens", 0) or 0),
                    cost_usd=float(u.get("cost_usd", 0.0) or 0.0),
                )
                session.add(case_item)

            failed_so_far = evaluated_count - passed_count
            if run_scope == "full_suite" and payload.stop_on_gate_failure:
                if (
                    (refutation_total - refutation_passed > 0)
                    or (anti_case_total - anti_case_passed > 0)
                    or (contamination_count > 0)
                    or (failed_so_far > max_allowed_failures)
                ):
                    early_stopped = True
                    break
    except BadRequestError as exc:
        run.status = "failed"
        run.completed_at = get_utc_now()
        await session.commit()
        raise HTTPException(status_code=400, detail=f"Erro de requisição ao provedor LLM: {exc}")
    except Exception as exc:
        run.status = "failed"
        run.completed_at = get_utc_now()
        await session.commit()
        raise HTTPException(status_code=500, detail=f"Falha ao executar bateria de avaliações: {exc}")

    denom = evaluated_count if early_stopped else len(cases)
    approval_rate = (passed_count / denom) if denom > 0 else 0.0
    if early_stopped:
        run.run_scope = "full_suite_early_stopped"
        run.total_cases = evaluated_count
    run.passed_cases = passed_count
    run.approval_rate = approval_rate
    run.refutation_total = refutation_total
    run.refutation_passed = refutation_passed
    run.anti_case_total = anti_case_total
    run.anti_case_passed = anti_case_passed
    run.contamination_count = contamination_count
    run.model = eff_model_seen
    run.judge_model = eff_judge_seen
    run.prompt_tokens = total_prompt_tok
    run.completion_tokens = total_comp_tok
    run.cached_tokens = total_cached_tok
    run.agent_cost_usd = round(total_agent_cost, 8)
    run.judge_cost_usd = round(total_judge_cost, 8)
    run.cost_usd = round(total_agent_cost + total_judge_cost, 8)
    run.status = "completed"
    run.completed_at = get_utc_now()

    await record_ledger_usage_async(
        client_id=str(version.client_id) if version.client_id else "internal",
        operation="eval_run_batch",
        usage={
            "model": eff_model_seen,
            "prompt_tokens": total_prompt_tok,
            "completion_tokens": total_comp_tok,
            "cached_tokens": total_cached_tok,
            "cost_usd": round(total_agent_cost + total_judge_cost, 8),
        },
        channel=getattr(version, "channel", None),
        execution_id=str(run.id),
        requested_model=version.model_name,
    )

    # Isolamento estrito de score: apenas suíte completa (sem early-stop) atualiza eval_score e status approved
    if early_stopped:
        if version.status != "published":
            version.status = "in_testing"
    elif run_scope == "full_suite":
        version.eval_score = approval_rate
        all_refutations_ok = (refutation_passed == refutation_total)
        all_anti_cases_ok = (anti_case_passed == anti_case_total)
        if approval_rate >= 0.90 and all_refutations_ok and all_anti_cases_ok and contamination_count == 0:
            if version.status != "published":
                version.status = "approved"
        else:
            if version.status != "published":
                version.status = "in_testing"
    else:
        if version.status == "draft":
            version.status = "in_testing"

    await session.commit()

    from sqlalchemy.orm import selectinload
    stmt_run = select(EvalRun).options(selectinload(EvalRun.cases)).where(EvalRun.id == run.id)
    result_run = await session.execute(stmt_run)
    return result_run.scalar_one()


@router.put("/datasets/{dataset_id}", response_model=EvalDatasetRead)
async def update_eval_dataset_case(
    dataset_id: UUID,
    payload: EvalDatasetUpdate,
    session: AsyncSession = Depends(get_db_session)
):
    """Atualiza os dados de um caso de teste existente com proteção Anti-Gaming em Casos de Refutação."""
    stmt = select(EvalDataset).where(EvalDataset.id == dataset_id)
    res = await session.execute(stmt)
    item = res.scalar_one_or_none()
    if not item:
        raise HTTPException(status_code=404, detail="Caso de teste não encontrado.")

    if not payload.updated_by or not str(payload.updated_by).strip():
        raise HTTPException(status_code=422, detail="O campo 'updated_by' é obrigatório para auditoria.")

    # Guardrail Anti-Gaming (Salvaguardas S4/S5): impede rebaixar ou desativar caso de refutação sem aval humano explícito
    downgrading_refutation = bool(item.is_refutation_case) and (
        payload.is_refutation_case is False or payload.is_active is False
    )
    if downgrading_refutation and (not payload.human_approved or not (payload.change_reason or "").strip()):
        raise HTTPException(
            status_code=422,
            detail=(
                "Salvaguarda Anti-Gaming (S4/S5): Rebaixar ou desativar um Caso de Refutação exige "
                "aprovação explícita do usuário ('human_approved=true' e 'change_reason' preenchido)."
            ),
        )

    update_data = payload.model_dump(exclude_unset=True)
    update_data.pop("human_approved", None)
    update_data.pop("change_reason", None)
    for field, value in update_data.items():
        setattr(item, field, value)
    item.updated_at = get_utc_now()

    await session.commit()
    await session.refresh(item)
    return item


@router.delete("/datasets/{dataset_id}")
async def delete_eval_dataset_case(
    dataset_id: UUID,
    deleted_by: Optional[str] = Query(None, description="E-mail do usuário que solicitou a exclusão"),
    human_approved: bool = Query(False, description="Confirmação explícita do usuário para excluir caso de refutação"),
    change_reason: Optional[str] = Query(None, description="Motivo auditado da exclusão"),
    session: AsyncSession = Depends(get_db_session)
):
    """Desativa um caso de teste do dataset de avaliações registrando autoria (soft-delete)."""
    stmt = select(EvalDataset).where(EvalDataset.id == dataset_id)
    res = await session.execute(stmt)
    item = res.scalar_one_or_none()
    if not item:
        raise HTTPException(status_code=404, detail="Caso de teste não encontrado.")

    if not deleted_by or not str(deleted_by).strip():
        raise HTTPException(status_code=422, detail="O parâmetro 'deleted_by' é obrigatório para exclusão auditada.")

    if bool(item.is_refutation_case) and (not human_approved or not (change_reason or "").strip()):
        raise HTTPException(
            status_code=422,
            detail=(
                "Salvaguarda Anti-Gaming (S4/S5): Excluir um Caso de Refutação exige "
                "aprovação explícita do usuário ('human_approved=true' e 'change_reason' preenchido)."
            ),
        )

    item.is_active = False
    item.deleted_by = deleted_by
    item.deleted_at = get_utc_now()
    await session.commit()
    return {"success": True, "message": "Caso de teste desativado com sucesso.", "deleted_by": deleted_by}

