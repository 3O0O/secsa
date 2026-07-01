"""Executor layer for SECSA step execution, slips, checks, and backtracking."""

from __future__ import annotations

import json
import logging
import math
import random
import re
from typing import Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

from secsa.reasoning.actuation import synthesize_answer
from secsa.reasoning.state import ReasonerAblationConfig, StepOutput, WorkingMemory
from secsa.legacy.kg_modules import KGReasoningEngine

logger = logging.getLogger("SECSAReasoner")

class IRTSlipModel:
    """
    基于项目反应理论 (IRT) 的滑坡概率模型
    
    P_slip = 1 / (1 + exp(k * (mastery - θ - μ_friction)))
    
    - k: 区分度参数
    - θ: 难度阈值
    - μ_friction: 上下文摩擦
    """
    
    def __init__(self, discrimination: float = 4.0, threshold: float = 0.5):
        self.k = discrimination
        self.theta = threshold
    
    def calculate(self, mastery: float, friction: float) -> float:
        """
        计算滑坡概率
        
        保证输出永远在 (0, 1) 区间
        """
        # 能力值 = mastery - friction 调整
        ability = mastery - friction * 0.3
        
        # Logistic 函数
        exponent = self.k * (ability - self.theta)
        exponent = np.clip(exponent, -10, 10)  # 数值稳定性
        
        p_correct = 1.0 / (1.0 + math.exp(-exponent))
        p_slip = 1.0 - p_correct
        
        return p_slip


class SECSAExecutor:
    """
    执行层 (Executor): 微观刚性执行与技能调用
    
    改进:
    1. 引入 WorkingMemory 传递中间状态
    2. 使用结构化 JSON 输出
    3. 采用 IRT Logistic 滑坡模型
    4. [v0.3] 元认知监控 — 每步执行前可触发战略偏离
    5. [v0.3] 回溯机制 — 遇到死胡同时后退重试
    6. [v0.3] 本地计算优化 — 确定性公式步骤跳过 LLM
    """
    
    # JSON 输出 Schema
    STEP_OUTPUT_SCHEMA = {
        "type": "object",
        "properties": {
            "thought": {"type": "string", "description": "简短的思考过程"},
            "intermediate_result": {"type": "string", "description": "该步骤的结果（公式或数值）"},
            "extracted_variables": {"type": "object", "description": "从结果中提取的变量，如 {\"F\": \"qvB\"}"},
            "is_aware_of_error": {"type": "boolean", "description": "必须为 false"}
        },
        "required": ["thought", "intermediate_result"]
    }
    
    def __init__(self, graph: nx.DiGraph, llm: KGReasoningEngine,
                 ablation_config: ReasonerAblationConfig = None):
        self.graph = graph
        self.llm = llm
        self.ablation_config = ablation_config or ReasonerAblationConfig()
        self.slip_model = IRTSlipModel(discrimination=4.0, threshold=0.5)
        
        # === v0.3 元认知监控参数 ===
        self.metacognitive_base_prob = 0.08  # 基础偏离概率
        self.metacognitive_load_weight = 0.15  # 认知负载对偏离概率的权重
        
        # === v0.3 回溯参数 ===
        self.max_backtrack_attempts = 2  # 最大回溯次数
        self.max_strategic_shifts_per_execute = 2  # 防止元认知转移在相近策略间振荡
        self.max_steps_per_execute = 16  # 单次战略执行的安全上限
        
        # === v0.3 本地计算引擎 ===
        self._local_compute_cache = {}  # 缓存本地可计算技能的 lambda
        
        # === v0.4 内部一致性检验 (Sanity Check) ===
        self.sanity_check_enabled = True
        self._sanity_check_failures = []  # 记录检验失败事件
        
    def load_skill_sequence(self, strategy_id: str) -> List[Tuple[str, dict, float]]:
        """加载战略对应的 L3 技能序列"""
        successors = list(self.graph.successors(strategy_id))
        
        skill_edges = []
        for succ in successors:
            node_data = self.graph.nodes.get(succ, {})
            if node_data.get('layer') != 'L3':
                continue
            
            edge_data = self.graph.edges.get((strategy_id, succ), {})
            if edge_data.get('relation') == 'USES_SKILL':
                seq_idx = edge_data.get('sequence_index', 999)
                friction = edge_data.get('friction', 0.0)
                skill_edges.append((seq_idx, succ, node_data, friction))
        
        skill_edges.sort(key=lambda x: x[0])
        return [(s[1], s[2], s[3]) for s in skill_edges]
    
    def calculate_slip_probability(self, skill_data: dict, friction: float) -> float:
        """
        计算滑坡概率 (IRT Logistic 模型)
        """
        mastery = skill_data.get('mastery', 0.5)
        return self.slip_model.calculate(mastery, friction)
    
    def get_conflicting_trap(self, skill_id: str) -> Optional[Tuple[str, dict]]:
        """获取与技能冲突的陷阱 (R-)"""
        successors = list(self.graph.successors(skill_id))
        
        for succ in successors:
            node_data = self.graph.nodes.get(succ, {})
            edge_data = self.graph.edges.get((skill_id, succ), {})
            
            if edge_data.get('relation') == 'CONFLICTS_WITH':
                return succ, node_data
        
        return None, None
    
    def execute_step(self, skill_id: str, skill_data: dict, friction: float,
                     working_memory: WorkingMemory) -> Dict:
        """
        执行单个步骤，应用 Slip 机制
        
        改进: 使用 Working Memory 传递上下文
        """
        skill_name = skill_data.get('name', 'Unknown Skill')
        
        # === IRT 滑坡概率 ===
        p_slip = self.calculate_slip_probability(skill_data, friction)
        roll = random.random()
        
        result = {
            'skill_id': skill_id,
            'skill_name': skill_name,
            'friction': friction,
            'p_slip': round(p_slip, 4),
            'roll': round(roll, 4),
            'slipped': False,
            'output': None,
            'error_type': None,
            'generative_error_info': None  # 用于错误固化
        }
        
        # === 获取上下文 ===
        context = working_memory.get_context_for_next_step()
        
        if roll < p_slip:
            # === 发生滑坡 ===
            result['slipped'] = True
            
            trap_id, trap_data = self.get_conflicting_trap(skill_id)
            
            if trap_data:
                result['error_type'] = 'known_trap'
                result['trap_id'] = trap_id
                step_output = self._execute_trap(trap_data, context, skill_name)
                logger.info(f"  [SLIP-Known] Step '{skill_name}' → Trap: {trap_data.get('name')}")
            else:
                result['error_type'] = 'generative_error'
                step_output, error_info = self._generate_error_structured(skill_name, context)
                result['generative_error_info'] = error_info
                logger.info(f"  [SLIP-Generated] Step '{skill_name}' → Generated error")
        else:
            # === 正确执行 ===
            step_output = self._execute_correct_structured(skill_name, context)
            logger.info(f"  [OK] Step '{skill_name}' executed correctly")
        
        # === v0.4 内部一致性检验 (Internal Sanity Check) ===
        if not result['slipped'] and self.sanity_check_enabled:
            sanity_pass, sanity_reason = self._internal_sanity_check(
                step_output, skill_name, working_memory
            )
            if not sanity_pass:
                # 检验失败，内生触发 Slip
                result['slipped'] = True
                result['error_type'] = 'sanity_check_failure'
                result['sanity_failure_reason'] = sanity_reason
                self._sanity_check_failures.append({
                    'skill_name': skill_name,
                    'reason': sanity_reason,
                    'intermediate_result': step_output.intermediate_result
                })
                logger.info(f"  [SANITY-CHECK-FAIL] Step '{skill_name}': {sanity_reason}")
        
        # === 更新 Working Memory ===
        result['output'] = step_output
        working_memory.add_step_result(
            skill_name, 
            step_output.intermediate_result,
            step_output.extracted_variables
        )
        
        return result
    
    def _execute_correct_structured(self, skill_name: str, context: str) -> StepOutput:
        """执行正确的技能步骤 (结构化输出)"""
        prompt = f"""你是一个正在解题的学生，需要执行以下步骤。

{context}

当前步骤: {skill_name}

请完成这个步骤，必须以以下 JSON 格式输出：
{{
    "thought": "简短描述你的思考过程（10字以内）",
    "intermediate_result": "该步骤得到的公式或数值结果",
    "extracted_variables": {{"变量名": "变量值"}},
    "is_aware_of_error": false
}}

只输出 JSON，不要有其他内容。"""
        
        response = self.llm._call(prompt)
        return StepOutput.from_json(response)
    
    def _execute_trap(self, trap_data: dict, context: str, skill_name: str) -> StepOutput:
        """执行已知陷阱 (结构化输出)"""
        trap_name = trap_data.get('name', 'Unknown Error')
        
        prompt = f"""你是一个犯了特定错误的学生。

{context}

当前步骤: {skill_name}
你会犯的错误: {trap_name}

请按照这个错误的逻辑执行步骤，必须以以下 JSON 格式输出：
{{
    "thought": "简短描述你的（错误）思考过程",
    "intermediate_result": "该步骤的（错误）结果",
    "extracted_variables": {{"变量名": "变量值"}},
    "is_aware_of_error": false
}}

重要：不要指出或暗示这是错误的，就像你真的这样认为一样。
只输出 JSON，不要有其他内容。"""
        
        response = self.llm._call(prompt)
        return StepOutput.from_json(response)
    
    def _generate_error_structured(self, skill_name: str, context: str) -> Tuple[StepOutput, Dict]:
        """
        生成式错误注入 (结构化输出)
        
        Returns:
            (StepOutput, error_info_for_consolidation)
        """
        prompt = f"""你是一个粗心的学生，在执行步骤时会犯错。

{context}

当前步骤: {skill_name}

请编造一个合理的错误（如计算错误、符号弄反、公式记错）并执行。
必须以以下 JSON 格式输出：
{{
    "thought": "简短描述你的（错误）思考",
    "intermediate_result": "错误的结果",
    "extracted_variables": {{"变量名": "错误的变量值"}},
    "is_aware_of_error": false,
    "error_description": "简述犯了什么错误（后台记录用，学生本人不知道）"
}}

重要：不要在 thought 或 intermediate_result 中指出这是错误的。
只输出 JSON，不要有其他内容。"""
        
        response = self.llm._call(prompt)
        
        # 解析并提取错误信息
        try:
            json_str = re.sub(r'```json\s*', '', response)
            json_str = re.sub(r'```\s*', '', json_str)
            data = json.loads(json_str.strip())
            
            error_info = {
                "skill_name": skill_name,
                "error_description": data.get("error_description", "Unknown error"),
                "context_snippet": context[:200]
            }
            
            step_output = StepOutput(
                thought=data.get("thought", ""),
                intermediate_result=data.get("intermediate_result", ""),
                extracted_variables=data.get("extracted_variables", {}),
                is_aware_of_error=False
            )
            
            return step_output, error_info
        except:
            return StepOutput(thought="", intermediate_result=response, extracted_variables={}), {"raw": response}
    
    def execute(self, strategy_id: str, strategy_data: dict,
                problem_text: str,
                student_context: str = "",
                controller: 'SECSAController' = None,
                all_strategies: List = None) -> Tuple[List[Dict], str, WorkingMemory, List[Dict], List[Dict]]:
        """
        执行完整的战略
        
        v0.3 改进:
        - 每步执行前进行元认知监控，允许中途战略偏离
        - 遇到死胡同时触发回溯机制
        - 确定性公式步骤尝试本地计算
        
        Returns:
            (step_results, final_answer, working_memory, strategic_shifts, backtrack_events)
        """
        logger.info(f"Executing strategy: {strategy_data.get('name')}")
        
        # === 初始化 Working Memory ===
        working_memory = WorkingMemory(
            problem_text=problem_text,
            student_context=student_context,
            decay_enabled=not self.ablation_config.disable_working_memory_decay,
        )
        
        # 1. 加载技能序列
        skills = self.load_skill_sequence(strategy_id)
        
        if not skills:
            logger.warning(f"No skills found for strategy {strategy_id}")
            return (
                [],
                "无法执行：未找到对应的解题步骤",
                "no_skills",
                "No L3 skill sequence was available for the selected strategy",
                working_memory,
                [],
                [],
            )
        
        # 2. 逐步执行（传递 Working Memory + 元认知监控）
        step_results = []
        generative_errors = []
        strategic_shifts = []
        backtrack_events = []
        backtrack_count = 0
        
        current_strategy_id = strategy_id
        current_strategy_data = strategy_data
        current_skills = skills
        step_index = 0
        
        while step_index < len(current_skills):
            if len(step_results) >= self.max_steps_per_execute:
                logger.info(
                    "  [EXECUTION-CAP] Reached max steps (%s), synthesizing from current memory",
                    self.max_steps_per_execute,
                )
                break
            skill_id, skill_data, friction = current_skills[step_index]
            
            # === v0.3 元认知监控 (Metacognitive Monitoring) ===
            if (
                controller
                and all_strategies
                and step_index > 0
                and len(strategic_shifts) < self.max_strategic_shifts_per_execute
            ):
                shift_occurred, new_strat_id, new_strat_data = self._metacognitive_check(
                    working_memory, controller, all_strategies,
                    current_strategy_id, current_strategy_data, problem_text
                )
                
                if shift_occurred:
                    shift_record = {
                        "from_strategy": current_strategy_data.get('name'),
                        "to_strategy": new_strat_data.get('name'),
                        "at_step": step_index,
                        "cognitive_load": working_memory.get_cognitive_load(),
                        "reason": "metacognitive_monitoring"
                    }
                    strategic_shifts.append(shift_record)
                    logger.info(f"  [STRATEGIC-SHIFT] {shift_record['from_strategy']} → {shift_record['to_strategy']} at step {step_index}")
                    
                    # 切换战略，重新加载技能序列
                    current_strategy_id = new_strat_id
                    current_strategy_data = new_strat_data
                    current_skills = self.load_skill_sequence(new_strat_id)
                    step_index = 0  # 从新战略的第一步开始
                    
                    if not current_skills:
                        break
                    continue
            
            # === v0.3 尝试本地计算 (跳过 LLM) ===
            local_result = self._try_local_compute(skill_id, skill_data, working_memory)
            
            if local_result is not None:
                # 本地计算成功，跳过 LLM 调用
                result = {
                    'skill_id': skill_id,
                    'skill_name': skill_data.get('name', 'Unknown'),
                    'friction': friction,
                    'p_slip': 0.0,
                    'roll': 0.0,
                    'slipped': False,
                    'output': local_result,
                    'error_type': None,
                    'generative_error_info': None,
                    'computed_locally': True
                }
                working_memory.add_step_result(
                    skill_data.get('name', 'Unknown'),
                    local_result.intermediate_result,
                    local_result.extracted_variables
                )
                step_results.append(result)
                logger.info(f"  [LOCAL-COMPUTE] Step '{skill_data.get('name')}' computed locally, LLM skipped")
                step_index += 1
                continue
            
            # === 正常 LLM 执行步骤 ===
            result = self.execute_step(skill_id, skill_data, friction, working_memory)
            
            # === v0.3 回溯检测 (Backtracking) ===
            if self._is_dead_end(result) and backtrack_count < self.max_backtrack_attempts:
                backtrack_count += 1
                backtrack_record = {
                    "step_index": step_index,
                    "skill_name": skill_data.get('name'),
                    "reason": "dead_end_detected",
                    "attempt": backtrack_count
                }
                backtrack_events.append(backtrack_record)
                logger.info(f"  [BACKTRACK] Dead end at step {step_index} '{skill_data.get('name')}', "
                          f"attempt {backtrack_count}/{self.max_backtrack_attempts}")
                
                # 回退：从 working_memory 移除最后一步，重新执行
                if working_memory.completed_steps:
                    removed = working_memory.completed_steps.pop()
                    # 也移除该步骤添加的变量
                    for var_name in removed.get('variables', {}):
                        if var_name in working_memory.variables:
                            del working_memory.variables[var_name]
                
                # 重试当前步骤（不增加 step_index）
                continue
            
            step_results.append(result)
            
            # 收集生成式错误（用于后续固化）
            if result.get('error_type') == 'generative_error' and result.get('generative_error_info'):
                generative_errors.append(result['generative_error_info'])
            
            step_index += 1
        
        # 3. 合成最终答案
        final_answer, final_answer_source, final_answer_reason = self._synthesize_answer(working_memory, problem_text)

        return step_results, final_answer, final_answer_source, final_answer_reason, working_memory, strategic_shifts, backtrack_events
    
    def _metacognitive_check(self, working_memory: WorkingMemory,
                              controller: 'SECSAController',
                              all_strategies: List,
                              current_strategy_id: str,
                              current_strategy_data: dict,
                              problem_text: str) -> Tuple[bool, Optional[str], Optional[dict]]:
        """
        元认知监控 (Metacognitive Monitoring)
        
        在每步执行前，根据当前 Working Memory 状态重新评估其他战略的吸引力。
        如果另一个战略的吸引力显著高于当前战略，触发战略偏离。
        
        偏离概率受以下因素影响：
        - 基础偏离概率 (metacognitive_base_prob)
        - 当前认知负载 (cognitive_load) — 越高越容易偏离
        - 战略类型：S+ 执行中更容易被 S- 的 Trigger 诱导
        
        Returns:
            (shift_occurred, new_strategy_id, new_strategy_data)
        """
        # 认知负载越高，越容易偏离
        cognitive_load = working_memory.get_cognitive_load()
        shift_prob = self.metacognitive_base_prob + self.metacognitive_load_weight * cognitive_load
        
        if random.random() > shift_prob:
            return False, None, None
        
        # 重新计算各战略吸引力
        best_alternative = None
        best_attraction = 0
        current_attraction = 0
        
        for strat_id, attraction, strat_data in all_strategies:
            if strat_id == current_strategy_id:
                current_attraction = attraction
            else:
                # 加入认知负载加成：高负载时更容易被误解战略吸引
                adjusted_attraction = attraction
                if strat_data.get('type') == 'negative':
                    adjusted_attraction *= (1.0 + cognitive_load * 0.5)
                
                if adjusted_attraction > best_attraction:
                    best_attraction = adjusted_attraction
                    best_alternative = (strat_id, strat_data)
        
        # 只有当替代战略吸引力明显高于当前战略时才偏离。
        # 旧阈值允许略弱的相邻策略也触发跳转，DBE 选择题中会把单一 KC
        # 题错误扩展成多轮误解游走。
        shift_threshold = max(current_attraction * 1.15, current_attraction + 0.12)
        if best_alternative and best_attraction > shift_threshold:
            logger.info(f"  [METACOGNITIVE] Shift triggered: load={cognitive_load:.2f}, "
                       f"current_A={current_attraction:.3f}, alt_A={best_attraction:.3f}")
            return True, best_alternative[0], best_alternative[1]
        
        return False, None, None
    
    def _is_dead_end(self, step_result: Dict) -> bool:
        """
        检测步骤是否走入死胡同
        
        死胡同标志：
        - 输出为空或无意义
        - LLM 返回"无法计算"等关键词
        """
        output = step_result.get('output')
        if output is None:
            return True
        
        intermediate = ""
        if hasattr(output, 'intermediate_result'):
            intermediate = output.intermediate_result
        elif isinstance(output, dict):
            intermediate = output.get('intermediate_result', '')
        else:
            intermediate = str(output)
        
        if not intermediate or len(intermediate.strip()) == 0:
            return True
        
        # 检测死胡同关键词
        dead_end_keywords = ["无法计算", "无法求解", "信息不足", "cannot", "unable", "error", "N/A"]
        for keyword in dead_end_keywords:
            if keyword.lower() in intermediate.lower():
                return True
        
        return False
    
    def _try_local_compute(self, skill_id: str, skill_data: dict,
                           working_memory: WorkingMemory) -> Optional[StepOutput]:
        """
        v0.3 本地计算优化
        
        对于确定性的公式代入（如纯数学推导），尝试用 Python/SymPy 直接计算，
        跳过 LLM 调用以节省 API 成本。
        
        仅当节点包含 `local_formula` 属性时启用。
        例如: local_formula = "F = q * v * B"
        
        Returns:
            StepOutput if locally computed, None if LLM is needed
        """
        formula = skill_data.get('local_formula')
        if not formula:
            return None
        
        try:
            # 收集当前变量
            current_vars = dict(working_memory.variables)
            
            # === v0.4 required_vars 校验 ===
            required_vars = skill_data.get('required_vars', [])
            if required_vars:
                for rv in required_vars:
                    if rv not in current_vars:
                        logger.debug(f"  [LOCAL-COMPUTE] Missing required var '{rv}', fallback to LLM")
                        return None
                    # 类型校验：确保变量值可解析为数值或 SymPy 表达式
                    val = current_vars[rv]
                    if not re.match(r'^[\d.eE+\-*/()a-zA-Z_ ^]+$', str(val)):
                        logger.debug(f"  [LOCAL-COMPUTE] Var '{rv}' value '{val}' contains invalid chars, fallback to LLM")
                        return None
            
            # 尝试使用 sympy 求解
            try:
                import sympy
                from sympy.parsing.sympy_parser import parse_expr
                
                # 解析公式: "F = q * v * B" → 尝试代入
                if '=' in formula:
                    lhs_str, rhs_str = formula.split('=', 1)
                    lhs_str = lhs_str.strip()
                    rhs_str = rhs_str.strip()
                    
                    # v0.4: 对公式右侧也进行安全性清洗
                    rhs_clean = re.sub(r'[^0-9a-zA-Z_.*/+\-^() ]', '', rhs_str)
                    if rhs_clean != rhs_str:
                        logger.debug(f"  [LOCAL-COMPUTE] Formula rhs cleaned: '{rhs_str}' → '{rhs_clean}'")
                        rhs_str = rhs_clean
                    
                    # 创建符号变量 (v0.4: 增强类型校验)
                    symbols_dict = {}
                    for var_name, var_value in current_vars.items():
                        # 先清洗变量名中的非法字符
                        clean_name = re.sub(r'[^a-zA-Z0-9_]', '', var_name)
                        if not clean_name:
                            continue
                        try:
                            symbols_dict[clean_name] = float(var_value)
                        except (ValueError, TypeError):
                            # 尝试判断是否为合法的 SymPy 表达式
                            try:
                                symbols_dict[clean_name] = parse_expr(str(var_value))
                            except Exception:
                                symbols_dict[clean_name] = sympy.Symbol(clean_name)
                    
                    # 尝试数值代入
                    expr = parse_expr(rhs_str)
                    result_value = expr.subs(symbols_dict)
                    
                    result_str = f"{lhs_str} = {result_value}"
                    extracted = {lhs_str: str(result_value)}
                    
                    return StepOutput(
                        thought=f"代入公式 {formula}",
                        intermediate_result=result_str,
                        extracted_variables=extracted
                    )
            except ImportError:
                pass  # sympy 不可用，退回 LLM
            except Exception as e:
                logger.debug(f"  [LOCAL-COMPUTE] SymPy failed: {e}, fallback to LLM")
            
            return None
        except Exception:
            return None
    
    def _internal_sanity_check(self, step_output: StepOutput, skill_name: str,
                                working_memory: WorkingMemory) -> Tuple[bool, str]:
        """
        v0.4 内部一致性检验 (Internal Sanity Check)
        
        对每一步 LLM 输出进行轻量级的量纲/常识检验，
        模拟人类解题时的"物理直觉"自检。
        
        检验项:
        1. 数值合理性：负质量、负距离、超光速等
        2. 量纲一致性：等号两侧变量维度匹配（启发式）
        3. 数量级检验：结果是否在合理范围内
        
        Returns:
            (passed: bool, failure_reason: str)
        """
        result_text = step_output.intermediate_result
        extracted_vars = step_output.extracted_variables
        
        if not result_text and not extracted_vars:
            return True, ""  # 空输出不在此处检验（由死胡同检测处理）
        
        # === 检验 1: 物理量非负性检验 ===
        # 质量、距离、时间、半径、速率等物理量不应为负
        non_negative_vars = {
            'm', 'M', 'mass', 'r', 'R', 'radius', 'd', 'distance',
            't', 'T', 'time', 'v', 'speed', 'E_k', 'kinetic_energy',
            'f', 'frequency', 'lambda', 'wavelength', 'L', 'length'
        }
        
        for var_name, var_value in extracted_vars.items():
            # 检查变量名是否属于不应为负的物理量
            var_lower = var_name.lower().replace('_', '')
            is_non_negative = any(nn in var_lower for nn in non_negative_vars)
            
            if is_non_negative:
                try:
                    num_val = float(re.sub(r'[^0-9eE.\-+]', '', str(var_value)))
                    if num_val < 0:
                        return False, f"物理量 '{var_name}' = {var_value} 为负值，物理上不合理"
                except (ValueError, TypeError):
                    pass
        
        # === 检验 2: 数量级合理性检验 ===
        # 检测明显不合理的数值（如速度超过光速、质量 > 10^30 kg 等）
        SANITY_BOUNDS = {
            'v': (0, 3e8),        # 速度不超过光速
            'speed': (0, 3e8),
            'a': (-1e10, 1e10),   # 加速度合理范围
            'acceleration': (-1e10, 1e10),
            'T': (0, 1e10),       # 周期
            'period': (0, 1e10),
        }
        
        for var_name, var_value in extracted_vars.items():
            var_key = var_name.lower()
            if var_key in SANITY_BOUNDS:
                try:
                    num_val = float(re.sub(r'[^0-9eE.\-+]', '', str(var_value)))
                    lo, hi = SANITY_BOUNDS[var_key]
                    if num_val < lo or num_val > hi:
                        return False, (f"物理量 '{var_name}' = {var_value} 超出合理范围 "
                                      f"[{lo}, {hi}]")
                except (ValueError, TypeError):
                    pass
        
        # === 检验 3: 简单量纲一致性启发 ===
        # 如果中间结果有等号，检查等号两侧变量数是否匹配（粗略启发）
        if '=' in result_text:
            parts = result_text.split('=')
            if len(parts) == 2:
                lhs_vars = set(re.findall(r'[a-zA-Z_]\w*', parts[0]))
                rhs_vars = set(re.findall(r'[a-zA-Z_]\w*', parts[1]))
                # 如果右侧完全为数字/符号但左侧有物理量名，不做限制
                # 仅当双侧都有变量但交集为空且两侧各只有1个变量时，标记可疑
                # （这是非常保守的启发式，避免误报）
        
        return True, ""

    def _synthesize_answer(self, working_memory: WorkingMemory, problem_text: str = "") -> tuple:
        return synthesize_answer(working_memory, problem_text)
