"""Reasoner actuation helpers for answer synthesis and choice calibration."""

from __future__ import annotations

import json
import logging
import re
from typing import Dict, List

from secsa.reasoning.state import WorkingMemory

logger = logging.getLogger("SECSAReasoner")

def synthesize_answer(working_memory: WorkingMemory, problem_text: str = "") -> tuple:
    """
    v0.5.1 改进型答案合成 (Improved Answer Synthesis)

    关键改进：检测题目类型并智能选择答案类型

    核心逻辑:
    1. 如果 WorkingMemory 无任何已完成步骤 → 交白卷
    2. 检测题目类型（方向性问题 vs 数值/公式问题）
    3. 根据题目类型优先选择对应的变量/结果
    4. 检查认知过载事件 → 若关键变量已遗忘，产生不完整/错误答案
    5. 从已完成的步骤中智能提取答案文本
    6. 返回 (answer, source, reason) 三元组

    这确保了:
    - 方向性问题优先返回方向变量（如 clockwise, counterclockwise）
    - 数值问题优先返回数值或公式
    - 如果学生的 Mastery 不足以保持工作记忆中的关键变量，
      最终答案必然是错误或空白的——符合知识追踪的因果闭环要求。

    Returns:
        (answer: str, source: str, reason: str) 三元组
    """
    # === Case 1: 无已完成步骤 → 交白卷 ===
    if not working_memory.completed_steps:
        logger.info("  [SYNTHESIZE] No completed steps — returning blank answer")
        return ("", "no_steps", "No completed steps in working memory")

    # === Case 2: 检测题目类型 ===
    # 从 problem_text 或第一步结果中推断题目类型
    text_to_analyze = (problem_text + " " + working_memory.completed_steps[0].get("result", "")).lower()

    # 检测是否为方向性问题
    direction_keywords = ['direction', '方向', 'clockwise', 'counterclockwise',
                         '顺时针', '逆时针', 'left', 'right', 'up', 'down',
                         'north', 'south', 'east', 'west', 'horizontal',
                         'vertical', 'opposite', 'same']
    is_direction_question = any(kw in text_to_analyze for kw in direction_keywords)

    # === Case 3: 智能答案提取 ===
    # 收集所有步骤的变量和结果
    all_variables = working_memory.variables.copy()
    all_steps = working_memory.completed_steps.copy()

    if is_direction_question:
        # === 方向性问题：优先查找方向类型的变量 ===
        direction_var_names = ['direction', 'current_direction', 'induced_current_direction',
                               'magnetic_field_direction', 'force_direction',
                               'velocity_direction', 'induced_current_direction_bc',
                               '方向', '电流方向']

        direction_vars = {}
        for var_name in direction_var_names:
            if var_name in all_variables:
                direction_vars[var_name] = all_variables[var_name]

        # 检查方向变量是否有冲突（如既有 clockwise 又有 counterclockwise）
        direction_values = list(direction_vars.values())
        if len(set(direction_values)) > 1:
            # 有冲突：选择最近生成的方向变量
            logger.warning(f"  [SYNTHESIZE] Conflicting direction values: {direction_vars}")
            # 倒序遍历步骤，找最后一个设置方向变量的步骤
            for step in reversed(all_steps):
                step_vars = step.get("variables", {})
                for var_name in direction_var_names:
                    if var_name in step_vars:
                        answer = step_vars[var_name]
                        logger.info(f"  [SYNTHESIZE] Direction from latest step: {answer}")
                        return (answer, "latest_direction_var",
                                f"Direction from most recent step ('{var_name}')")

        # 无冲突：直接返回方向值
        if direction_vars:
            # 优先返回更具体的变量值
            preferred_vars = ['induced_current_direction', 'induced_current_direction_bc',
                              'current_direction', 'direction']
            for pref in preferred_vars:
                if pref in direction_vars:
                    answer = direction_vars[pref]
                    logger.info(f"  [SYNTHESIZE] Direction answer: {answer} (from {pref})")
                    return (answer, pref, f"Direction from variable '{pref}'")

            # 没有首选变量，返回第一个方向变量
            var_name, value = next(iter(direction_vars.items()))
            logger.info(f"  [SYNTHESIZE] Direction answer: {value} (from {var_name})")
            return (value, var_name, f"Direction from variable '{var_name}'")

        # 没有找到方向变量，回退到常规逻辑
        logger.info("  [SYNTHESIZE] Direction question but no direction vars found, fallback")

    # === Case 4: 数值/公式问题（或回退逻辑） ===
    # 提取最后一步的原始结果
    last_step = all_steps[-1]
    last_result = last_step.get("result", "").strip()
    last_step_name = last_step.get("step", "unknown")

    if not last_result:
        logger.info(f"  [SYNTHESIZE] Last step '{last_step_name}' has empty result — blank answer")
        return ("", "empty_result", f"Last step '{last_step_name}' has empty result")

    # 检查认知过载导致的退化
    has_memory_loss = working_memory.has_overload_events()
    decayed_vars = set(working_memory._decayed_variables.keys())
    active_vars = set(all_variables.keys())

    if has_memory_loss:
        # 检查最后一步的结果中引用了哪些变量名
        referenced_vars = set(re.findall(r'[a-zA-Z_]\w*', last_result))
        # 排除常见数学函数名和关键字
        math_keywords = {'sin', 'cos', 'tan', 'log', 'ln', 'sqrt', 'pi', 'exp',
                         'abs', 'max', 'min', 'sum', 'int', 'float', 'e'}
        referenced_vars -= math_keywords

        # 丢失的变量 = 在结果中被引用但已从工作记忆中遗忘的变量
        lost_vars = referenced_vars & decayed_vars - active_vars

        if lost_vars:
            logger.info(f"  [SYNTHESIZE] Cognitive overload — lost variables: {lost_vars}")
            # 模拟学生"记不清"的效果：
            # 如果丢失变量超过一半引用量，交白卷
            if len(lost_vars) > len(referenced_vars) * 0.5:
                logger.info("  [SYNTHESIZE] Too many variables lost — returning blank")
                return ("", "memory_overload", "Too many variables lost due to cognitive overload")
            else:
                # 部分变量丢失：在结果中将丢失变量替换为 "?" 标记
                degraded_result = last_result
                for var in lost_vars:
                    degraded_result = re.sub(
                        rf'\b{re.escape(var)}\b', '?', degraded_result
                    )
                logger.info(f"  [SYNTHESIZE] Partial memory loss — degraded: {degraded_result}")
                return (degraded_result, "degraded", f"Partial memory loss, lost: {lost_vars}")

    # === Case 5: 正常路径 — 纯文本提取，不做推导 ===
    # 优先使用最后一步的变量值作为最终答案
    last_step_vars = last_step.get("variables", {})

    # 策略 A: 如果最后一步只产出了一个变量，直接返回其值
    if len(last_step_vars) == 1:
        var_name, var_value = next(iter(last_step_vars.items()))
        answer = f"{var_name} = {var_value}"
        logger.info(f"  [SYNTHESIZE] Single-var extraction: {answer}")
        return (answer, "single_var", f"Single variable from last step: {var_name}")

    # 策略 B: 如果最后一步的 intermediate_result 中包含等号（公式/数值结果），
    # 直接返回（这已经是步骤执行的自然产出，不需要推导）
    if '=' in last_result:
        # 但要检查是否是方向性问题却返回了公式
        if is_direction_question and not any(kw in last_result.lower() for kw in ['clockwise', 'counterclockwise', '顺时针', '逆时针', 'direction', '方向']):
            logger.warning(f"  [SYNTHESIZE] Direction question but formula returned, trying to find direction in earlier steps")
            # 尝试在之前的步骤中找方向
            for step in reversed(all_steps[:-1]):
                step_result = step.get("result", "")
                if any(kw in step_result.lower() for kw in ['clockwise', 'counterclockwise', '顺时针', '逆时针']):
                    logger.info(f"  [SYNTHESIZE] Found direction in earlier step: {step_result}")
                    return (step_result, "earlier_direction", "Found direction in earlier step")
        logger.info(f"  [SYNTHESIZE] Direct extraction from last step: {last_result}")
        return (last_result, "direct_extraction", "Direct extraction from last step result")

    # 策略 C: 最后一步有多个变量或结果格式不规范
    # 仅用 LLM 做"格式化提取"，严格禁止推导
    if last_step_vars:
        # 拼接所有已知变量
        vars_str = ", ".join(f"{k} = {v}" for k, v in last_step_vars.items())
        answer = f"{last_result} (其中 {vars_str})"
        logger.info(f"  [SYNTHESIZE] Multi-var assembly: {answer}")
        return (answer, "multi_var", f"Multi-variable assembly from last step")

    # 策略 D: Fallback — 直接返回最后一步的原始结果
    logger.info(f"  [SYNTHESIZE] Raw fallback: {last_result}")
    return (last_result, "raw_fallback", "Raw fallback to last step result")


def calibrate_choice_with_llm(
    llm,
    *,
    problem_text: str,
    choices: List[Dict],
    student_context: str,
    trace: Dict,
    initial_choice: str = "",
) -> Dict:
    """
    Response actuation for visible-choice educational datasets.

    The reasoner trace can be a mix of expert steps, slips, and late
    self-corrections.  This calibration step predicts the student's final
    selected option from visible choices, using only prior student evidence
    and the SECSA cognitive trace.  It must not receive hidden correctness
    labels.
    """
    visible_choices = []
    for choice in choices or []:
        choice_id = str(choice.get("id", "")).strip()
        choice_text = str(choice.get("text", "")).strip()
        if choice_id or choice_text:
            visible_choices.append(f"{choice_id}. {choice_text}".strip())

    if not visible_choices:
        return {"selected_choice": "", "rationale": "No visible choices"}

    trace_steps = []
    for step in (trace.get("execution_steps", []) or [])[-10:]:
        if not isinstance(step, dict):
            continue
        result = str(step.get("result", "") or "").strip()
        variables = step.get("variables", {}) or {}
        slipped = bool(step.get("slipped", False))
        error_type = str(step.get("error_type", "") or "")
        if not result and not variables:
            continue
        trace_steps.append({
            "result": result[:240],
            "variables": variables,
            "slipped": slipped,
            "error_type": error_type,
        })

    prompt = f"""你是 SECSA 的最终作答校准模块。任务是预测这个学生在当前选择题中最终会选择哪个可见选项。

只能使用以下信息：
1. 当前题面和可见选项；
2. 学生过往作答摘要（只包含过去尝试）；
3. SECSA 已生成的认知轨迹（包含正确步骤、滑坡和误解）。

    不要使用任何当前题的隐藏正确答案；不要把学生强行纠正成专家答案。若轨迹中后期出现专家式纠正，但学生在当前或相关 KC 上历史掌握很弱，应优先保留与滑坡/误解一致的可见干扰项。若 selected_strategy 或 strategy_type 显示当前路线是 negative / confusing / misconception，则末步中看似正确的语法不能自动覆盖该误解路线；应选择最符合误解机制的可见选项。若轨迹和历史都支持掌握良好，则可选择专家式答案。

当前题目：
{problem_text[:2500]}

可见选项：
{chr(10).join(visible_choices)}

学生画像：
{student_context[:2000]}

初始选择器输出：{initial_choice or "无"}
SECSA 最终答案：{str(trace.get("final_answer", ""))[:500]}
已选策略：{str(trace.get("selected_strategy", ""))[:300]}
策略类型：{str(trace.get("strategy_type", ""))[:100]}
最近轨迹片段(JSON)：{json.dumps(trace_steps, ensure_ascii=False)[:3500]}

只输出 JSON：
{{
  "selected_choice": "选项字母或完整选项文本",
  "confidence": 0.0,
  "rationale": "一句话说明依据"
}}"""

    try:
        response = llm._call(prompt)
        json_str = re.sub(r'```json\s*', '', str(response))
        json_str = re.sub(r'```\s*', '', json_str)
        data = json.loads(json_str.strip())
        return {
            "selected_choice": str(data.get("selected_choice", "")).strip(),
            "confidence": data.get("confidence", 0.0),
            "rationale": str(data.get("rationale", "")).strip(),
        }
    except Exception as exc:
        logger.warning(f"[CHOICE-CALIBRATION] Failed: {exc}")
        return {"selected_choice": "", "rationale": f"calibration_failed: {exc}"}
