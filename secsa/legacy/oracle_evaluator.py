"""
SECSA Oracle Evaluator (v0.3)
======================
外部评估器，用于：
1. 对比 Agent 输出与标准答案
2. 定位错误步骤
3. 生成反馈信号用于演化

v0.3 改进:
- 集成 SymPy 符号计算引擎，解决物理/数学符号等价性盲区
- 修复错误学分分配问题 (Credit Assignment)

Author: SECSA Team
Date: 2026-03-11
"""

import json
import logging
import re
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from secsa.legacy.kg_modules import KGReasoningEngine, KGEmbedder
from secsa.legacy.kg_config import KG_CONFIG

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [SECSA-Oracle] - %(message)s')
logger = logging.getLogger("SECSAOracle")


@dataclass
class EvaluationResult:
    """评估结果"""
    problem_id: str
    is_correct: bool
    score: float  # 0.0 - 1.0
    correct_answer: str
    agent_answer: str
    
    # 错误诊断
    error_step_index: Optional[int] = None  # 出错的步骤索引 (0-based)
    error_step_name: Optional[str] = None
    error_type: Optional[str] = None  # 'conceptual' / 'computational' / 'strategic'
    error_description: Optional[str] = None
    
    # 用于演化的反馈信号
    feedback_signals: Dict = field(default_factory=dict)
    
    def to_dict(self) -> Dict:
        return {
            "problem_id": self.problem_id,
            "is_correct": self.is_correct,
            "score": self.score,
            "correct_answer": self.correct_answer,
            "agent_answer": self.agent_answer,
            "error_step_index": self.error_step_index,
            "error_step_name": self.error_step_name,
            "error_type": self.error_type,
            "error_description": self.error_description,
            "feedback_signals": self.feedback_signals
        }


class SECSAOracle:
    """
    SECSA 外部评估器 (Oracle)
    
    职责:
    1. 评估 Agent 的答案是否正确
    2. 定位错误发生在哪个步骤
    3. 分类错误类型
    4. 生成演化反馈信号
    """
    
    def __init__(self, ground_truth_path: str = None):
        """
        Args:
            ground_truth_path: 标准答案数据源路径
        """
        self.llm = KGReasoningEngine()
        self.embedder = KGEmbedder()
        
        # 加载 Ground Truth
        if ground_truth_path is None:
            ground_truth_path = KG_CONFIG.get("data_file", "physics_data.json")
        
        self.ground_truth = self._load_ground_truth(ground_truth_path)
        logger.info(f"Oracle initialized with {len(self.ground_truth)} ground truth entries")
    
    def _load_ground_truth(self, path: str) -> Dict[str, Dict]:
        """加载标准答案"""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                raw_data = json.load(f)
            
            ground_truth = {}
            for user_log in raw_data:
                for log in user_log.get("logs", []):
                    prob_id = f"q_{log['exer_id']}"
                    ground_truth[prob_id] = {
                        "text": re.sub(r'<[^>]+>', '', log.get("exer_content", "")).strip(),
                        "answer": log.get("exer_answer", ""),
                        "analysis": re.sub(r'<[^>]+>', '', log.get("exer_analysis", "")).strip(),
                        "knowledge": log.get("know_name", "")
                    }
            
            return ground_truth
        except FileNotFoundError:
            logger.error(f"Ground truth file not found: {path}")
            return {}
    
    def evaluate(self, trace: 'ReasoningTrace') -> EvaluationResult:
        """
        评估推理轨迹
        
        Args:
            trace: ReasoningTrace 对象（来自 SECSAReasoner）
            
        Returns:
            EvaluationResult
        """
        problem_id = trace.problem_id
        agent_answer = trace.final_answer
        
        # 获取标准答案
        gt = self.ground_truth.get(problem_id)
        
        if gt is None:
            # 如果没有 ground truth，尝试用 LLM 评估
            return self._evaluate_with_llm(trace)
        
        correct_answer = gt.get("answer", "")
        analysis = gt.get("analysis", "")
        
        # Step 1: 判断答案是否正确
        is_correct, score = self._check_answer(agent_answer, correct_answer, analysis)
        
        result = EvaluationResult(
            problem_id=problem_id,
            is_correct=is_correct,
            score=score,
            correct_answer=correct_answer,
            agent_answer=agent_answer
        )
        
        # Step 2: 如果错误，定位错误步骤
        if not is_correct and trace.execution_steps:
            error_info = self._locate_error(trace, correct_answer, analysis)

            # === v0.5.1: 严格验证 step_index 和 step_name 的一致性 ===
            step_idx = error_info.get("step_index")
            step_name_from_llm = error_info.get("step_name")

            # 安全获取 step_name
            if step_idx is not None and 0 <= step_idx < len(trace.execution_steps):
                # 直接从 trace.execution_steps 获取 step_name，确保一致性
                result.error_step_index = step_idx
                result.error_step_name = trace.execution_steps[step_idx].get("skill_name")
                logger.info(f"[ERROR-LOCATION] Step {step_idx}: {result.error_step_name}")
            else:
                # 索引无效，回退到 LLM 返回的 step_name
                result.error_step_index = step_idx
                result.error_step_name = step_name_from_llm
                logger.warning(f"[ERROR-LOCATION] Invalid step index {step_idx}, using LLM name: {step_name_from_llm}")

            result.error_type = error_info.get("error_type")
            result.error_description = error_info.get("description")
        
        # Step 3: 生成演化反馈信号
        result.feedback_signals = self._generate_feedback_signals(trace, result)
        
        return result
    
    def _check_answer(self, agent_answer: str, correct_answer: str, analysis: str) -> Tuple[bool, float]:
        """
        检查答案是否正确
        
        v0.3 改进: 三级判断策略
        1. SymPy 符号等价性检查 (绝对严谨)
        2. 语义相似度快速检查
        3. LLM 精确判断 (最后兆底)
        
        Returns:
            (is_correct, score)
        """
        if not agent_answer or not correct_answer:
            return False, 0.0
        
        # === Step 0: SymPy 符号等价性检查 ===
        symbolic_result = self._check_symbolic_equivalence(agent_answer, correct_answer)
        if symbolic_result is not None:
            return symbolic_result, 1.0 if symbolic_result else 0.0
        
        # === Step 1: 语义相似度快速检查 ===
        agent_emb = self.embedder.encode_single(agent_answer)
        correct_emb = self.embedder.encode_single(correct_answer + " " + analysis)
        similarity = float(max(0, sum(agent_emb * correct_emb)))
        
        if similarity > 0.85:
            return True, similarity
        
        # === Step 2: LLM 精确判断 ===
        prompt = f"""请判断学生答案是否正确。

标准答案: {correct_answer}
标准解析: {analysis[:200]}

学生答案: {agent_answer}

注意：如果答案在数学/物理上等价（如同一公式的不同形式），应判定为正确。

请以 JSON 格式输出：
{{
    "is_correct": true/false,
    "score": 0.0-1.0,
    "reason": "简短说明"
}}

只输出 JSON。"""
        
        try:
            response = self.llm._call(prompt)
            response = re.sub(r'```json\s*', '', response)
            response = re.sub(r'```\s*', '', response)
            data = json.loads(response.strip())
            return data.get("is_correct", False), data.get("score", 0.0)
        except:
            return similarity > 0.7, similarity
    
    def _check_symbolic_equivalence(self, agent_answer: str, correct_answer: str) -> Optional[bool]:
        """
        v0.3 SymPy 符号等价性检查
        
        使用 sympy.simplify(agent - correct) == 0 判断公式是否等价。
        例如: r = mv/(qB) 和 r = v/(qB/m) 在符号学上完全等价。
        
        Returns:
            True/False if symbolic check succeeds, None if unable to parse
        """
        try:
            import sympy
            from sympy.parsing.sympy_parser import (
                parse_expr, standard_transformations, 
                implicit_multiplication_application, convert_xor
            )
            
            transformations = standard_transformations + (implicit_multiplication_application, convert_xor)
            
            def extract_expression(text: str) -> Optional[str]:
                """从自然语言中提取数学表达式"""
                # 移除常见前缀如 "r = ", "F = " 等
                text = text.strip()
                if '=' in text:
                    parts = text.split('=')
                    text = parts[-1].strip()  # 取等号右边的表达式
                
                # 移除单位
                units = ['m/s', 'm/s²', 'N', 'kg', 'J', 'W', 'Pa', 'Hz', 'V', 'A', 'T', 'Ω',
                         'm', 's', 'C', 'rad', 'rad/s']
                for unit in sorted(units, key=len, reverse=True):
                    text = text.replace(unit, '').strip()
                
                # 移除中文字符
                text = re.sub(r'[\u4e00-\u9fff]+', '', text).strip()
                
                return text if text else None
            
            agent_expr_str = extract_expression(agent_answer)
            correct_expr_str = extract_expression(correct_answer)
            
            if not agent_expr_str or not correct_expr_str:
                return None
            
            # 尝试解析为 SymPy 表达式
            agent_expr = parse_expr(agent_expr_str, transformations=transformations)
            correct_expr = parse_expr(correct_expr_str, transformations=transformations)
            
            # 符号等价性检查
            diff = sympy.simplify(agent_expr - correct_expr)
            if diff == 0:
                logger.info(f"[SYMBOLIC-CHECK] Expressions are equivalent: '{agent_expr_str}' == '{correct_expr_str}'")
                return True
            
            # 尝试比率检查 (处理符号差异)
            try:
                ratio = sympy.simplify(agent_expr / correct_expr)
                if ratio == 1:
                    logger.info(f"[SYMBOLIC-CHECK] Expressions are equivalent (ratio=1)")
                    return True
            except:
                pass
            
            logger.info(f"[SYMBOLIC-CHECK] Expressions differ: diff = {diff}")
            return False
            
        except ImportError:
            logger.debug("SymPy not available, skipping symbolic check")
            return None
        except Exception as e:
            logger.debug(f"Symbolic check failed: {e}")
            return None
    
    def _locate_error(self, trace: 'ReasoningTrace', correct_answer: str, analysis: str) -> Dict:
        """
        定位错误步骤
        """
        steps_info = []
        for i, step in enumerate(trace.execution_steps):
            output = step.get('output')
            if hasattr(output, 'intermediate_result'):
                result = output.intermediate_result
            elif isinstance(output, dict):
                result = output.get('intermediate_result', str(output))
            else:
                result = str(output)
            
            steps_info.append(f"Step {i+1} ({step['skill_name']}): {result}")
        
        steps_text = "\n".join(steps_info)
        
        prompt = f"""分析学生的解题过程，找出第一个出错的步骤。

题目答案: {correct_answer}
标准解析: {analysis[:300]}

学生解题步骤:
{steps_text}

学生最终答案: {trace.final_answer}

请以 JSON 格式输出：
{{
    "error_step_index": 数字（从0开始，如果全对则为-1）,
    "error_type": "conceptual"/"computational"/"strategic",
    "description": "简短描述错误原因"
}}

错误类型说明：
- conceptual: 概念理解错误（如公式记错）
- computational: 计算错误（如数字算错）
- strategic: 战略选择错误（如方法不对）

只输出 JSON。"""
        
        try:
            response = self.llm._call(prompt)
            response = re.sub(r'```json\s*', '', response)
            response = re.sub(r'```\s*', '', response)
            data = json.loads(response.strip())
            
            step_idx = data.get("error_step_index", -1)
            step_name = None
            if 0 <= step_idx < len(trace.execution_steps):
                step_name = trace.execution_steps[step_idx].get("skill_name")
            
            return {
                "step_index": step_idx if step_idx >= 0 else None,
                "step_name": step_name,
                "error_type": data.get("error_type"),
                "description": data.get("description")
            }
        except:
            return {"step_index": None, "error_type": "unknown", "description": "评估失败"}
    
    def _evaluate_with_llm(self, trace: 'ReasoningTrace') -> EvaluationResult:
        """
        没有 ground truth 时，用 LLM 直接评估
        """
        prompt = f"""请评估以下物理题的解答是否正确。

题目: {trace.problem_text[:400]}

学生答案: {trace.final_answer}

请以 JSON 格式输出：
{{
    "is_correct": true/false,
    "score": 0.0-1.0,
    "error_description": "如果错误，简述原因"
}}

只输出 JSON。"""
        
        try:
            response = self.llm._call(prompt)
            response = re.sub(r'```json\s*', '', response)
            response = re.sub(r'```\s*', '', response)
            data = json.loads(response.strip())
            
            return EvaluationResult(
                problem_id=trace.problem_id,
                is_correct=data.get("is_correct", False),
                score=data.get("score", 0.0),
                correct_answer="(LLM 评估)",
                agent_answer=trace.final_answer,
                error_description=data.get("error_description")
            )
        except:
            return EvaluationResult(
                problem_id=trace.problem_id,
                is_correct=False,
                score=0.0,
                correct_answer="(评估失败)",
                agent_answer=trace.final_answer
            )
    
    def _generate_feedback_signals(self, trace: 'ReasoningTrace', result: EvaluationResult) -> Dict:
        """
        生成用于演化的反馈信号
        
        v0.3 改进: 修复错误学分分配 (Credit Assignment) 问题
        - 错误步骤前的正确步骤：正向奖励 (+0.03)
        - 错误步骤本身：强负反馈 (-0.1)
        - 错误步骤后的步骤：评估其算子逻辑是否正确，
          如果算子逻辑正确（仅因输入错误导致结果错）则保持mastery不变
        """
        signals = {
            "reward": 1.0 if result.is_correct else -1.0,
            "score": result.score,
            
            # Model Evolution 信号
            "mastery_updates": [],
            
            # Tool Evolution 信号
            "error_consolidation": None,
            
            # Prompt Evolution 信号
            "trigger_adjustment": None
        }
        
        if result.is_correct:
            # 正确：提升相关节点的 mastery
            for step in trace.execution_steps:
                signals["mastery_updates"].append({
                    "skill_id": step.get("skill_id"),
                    "skill_name": step.get("skill_name"),
                    "delta": +0.05  # 正向更新
                })
        else:
            # 错误：分别处理不同位置的步骤
            error_idx = result.error_step_index
            
            if error_idx is not None:
                for i, step in enumerate(trace.execution_steps):
                    if i < error_idx:
                        # 错误前的步骤：逻辑正确，给予小奖励
                        signals["mastery_updates"].append({
                            "skill_id": step.get("skill_id"),
                            "skill_name": step.get("skill_name"),
                            "delta": +0.03
                        })
                    elif i == error_idx:
                        # 错误步骤本身：强负反馈
                        signals["mastery_updates"].append({
                            "skill_id": step.get("skill_id"),
                            "skill_name": step.get("skill_name"),
                            "delta": -0.1
                        })
                    else:
                        # 错误后的步骤：评估算子逻辑是否正确
                        operator_correct = self._check_operator_correctness(
                            step, trace.execution_steps, error_idx
                        )
                        if operator_correct:
                            # 算子逻辑正确，mastery 保持不变
                            signals["mastery_updates"].append({
                                "skill_id": step.get("skill_id"),
                                "skill_name": step.get("skill_name"),
                                "delta": 0.0,  # 保持不变
                                "note": "operator_correct_input_wrong"
                            })
                        else:
                            # 算子逻辑也错误，轻微惩罚
                            signals["mastery_updates"].append({
                                "skill_id": step.get("skill_id"),
                                "skill_name": step.get("skill_name"),
                                "delta": -0.05
                            })
            else:
                # 无法定位错误步骤：均匀轻微惩罚
                for step in trace.execution_steps:
                    signals["mastery_updates"].append({
                        "skill_id": step.get("skill_id"),
                        "skill_name": step.get("skill_name"),
                        "delta": -0.03
                    })
            
            # 2. 如果有生成式错误，标记用于固化
            if trace.generative_errors:
                signals["error_consolidation"] = {
                    "errors": trace.generative_errors,
                    "error_step_index": result.error_step_index,
                    "error_type": result.error_type,
                    "description": result.error_description
                }
            
            # 3. 如果选了 S-，调整 Trigger 权重
            if trace.strategy_type == "negative":
                signals["trigger_adjustment"] = {
                    "strategy": trace.selected_strategy,
                    "action": "decrease_weight",
                    "reason": "负向战略导致错误"
                }

        # === v0.5.1: 聚合 mastery_updates，避免同一 skill_id 重复更新 ===
        mastery_updates_raw = signals["mastery_updates"]
        if mastery_updates_raw:
            # 按 skill_id 聚合 delta
            aggregated = {}
            for update in mastery_updates_raw:
                skill_id = update.get("skill_id")
                skill_name = update.get("skill_name")
                delta = update.get("delta", 0)

                if skill_id not in aggregated:
                    aggregated[skill_id] = {
                        "skill_id": skill_id,
                        "skill_name": skill_name,
                        "delta": 0,
                        "count": 0
                    }

                aggregated[skill_id]["delta"] += delta
                aggregated[skill_id]["count"] += 1

            # 转换为列表
            signals["mastery_updates"] = list(aggregated.values())

            # 记录去重统计
            signals["mastery_updates_dedup_stats"] = {
                "before": len(mastery_updates_raw),
                "after": len(signals["mastery_updates"]),
                "removed": len(mastery_updates_raw) - len(signals["mastery_updates"])
            }

            logger.info(f"[CREDIT-ASSIGNMENT] Deduplicated mastery_updates: "
                       f"{len(mastery_updates_raw)} → {len(signals['mastery_updates'])} "
                       f"(removed {signals['mastery_updates_dedup_stats']['removed']} duplicates)")

        return signals
    
    def _check_operator_correctness(self, step: Dict, all_steps: List[Dict], 
                                     error_idx: int) -> bool:
        """
        v0.3 算子逻辑正确性检查
        
        判断错误后的某步骤：其算子逻辑（公式/方法）是否正确，
        即便由于前面步骤的错误输入导致结果不对。
        
        例如: Step 1 算错了力 F，Step 2 用 F=ma 算 a，公式是对的，
        只是因为 F 的值错了导致 a 也错——这种情况下 Step 2 的 mastery 应保持不变。
        """
        skill_name = step.get('skill_name', '')
        
        # 如果该步骤本身没有发生 Slip，则认为算子逻辑正确
        if not step.get('slipped', False):
            return True
        
        # 如果有已知陷阱 (known_trap)，则算子逻辑本身就是错的
        if step.get('error_type') == 'known_trap':
            return False
        
        # 如果是生成式错误，算子逻辑也是错的
        if step.get('error_type') == 'generative_error':
            return False
        
        # 默认认为算子正确（仅输入错误传播）
        return True


# ============================================================
# 批量评估
# ============================================================

class BatchEvaluator:
    """
    批量评估器
    """
    
    def __init__(self):
        self.oracle = SECSAOracle()
    
    def evaluate_traces(self, traces: List['ReasoningTrace']) -> Dict:
        """
        批量评估多个轨迹
        """
        results = []
        correct_count = 0
        total_score = 0.0
        
        for trace in traces:
            result = self.oracle.evaluate(trace)
            results.append(result)
            
            if result.is_correct:
                correct_count += 1
            total_score += result.score
        
        return {
            "total": len(traces),
            "correct": correct_count,
            "accuracy": correct_count / len(traces) if traces else 0,
            "average_score": total_score / len(traces) if traces else 0,
            "results": results
        }


#
