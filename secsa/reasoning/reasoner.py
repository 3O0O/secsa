"""Top-level SECSA reasoner orchestration."""

from __future__ import annotations

import json
import logging
from typing import Dict, List, Optional

import networkx as nx

from secsa.reasoning.actuation import calibrate_choice_with_llm
from secsa.reasoning.controller import SECSAController
from secsa.reasoning.executor import SECSAExecutor
from secsa.reasoning.state import ReasonerAblationConfig, ReasoningTrace
from secsa.legacy.kg_config import KG_CONFIG
from secsa.legacy.kg_modules import KGEmbedder, KGReasoningEngine
from secsa.paths import DEFAULT_DBE_GRAPH_PATH

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [SECSA-Reasoner] - %(message)s')
logger = logging.getLogger("SECSAReasoner")

class SECSAReasoner:
    """
    SECSA 双层概率推理机 (v0.4)
    
    v0.3 新特性:
    - 元认知监控: 支持执行中途战略偏离
    - 回溯机制: 遇到死胡同时后退重试
    - 有限容量工作记忆: 基于衰减的认知过载模型
    - 本地计算优化: 确定性步骤跳过 LLM
    
    v0.4 新特性:
    - 情景记忆闭环: Controller 规划时检索 episodic_memory，成功案例附加 Familiarity Bonus
    - 子目标路由: 支持跨概念多 L2 战略串联执行
    - 内部一致性检验: 每步 LLM 调用后进行量纲/常识校验
    - 本地计算鲁棒性: WorkingMemory 变量值正则清洗 + required_vars 校验
    """
    
    def __init__(self, graph_path: str = None, evolution=None, ablations=None):
        """
        Args:
            graph_path: 知识图谱文件路径
            evolution: SECSAEvolution 实例（可选）。传入后可启用情景记忆闭环，
                       让 Controller 在规划阶段读取 episodic_memory 中的成功案例。
        """
        self.ablation_config = ReasonerAblationConfig.from_dict(ablations)
        self.embedder = KGEmbedder()
        self.llm = KGReasoningEngine()
        
        if graph_path is None:
            graph_path = KG_CONFIG.get("output_file", DEFAULT_DBE_GRAPH_PATH)
        
        self.graph = self._load_graph(graph_path)
        self.graph_path = graph_path
        
        # === v0.4 接入 SECSAEvolution 实例 ===
        self.evolution = evolution
        
        self.controller = SECSAController(
            self.graph,
            self.embedder,
            evolution=evolution,
            ablation_config=self.ablation_config,
        )
        self.executor = SECSAExecutor(
            self.graph,
            self.llm,
            ablation_config=self.ablation_config,
        )
        
        # === v0.4 子目标路由参数 ===
        self.max_sub_goals = 3  # 最大串联战略数
        
        ablation_note = (
            f", ablations={self.ablation_config.to_dict()}"
            if self.ablation_config.is_active()
            else ""
        )
        logger.info(f"SECSAReasoner v0.4 initialized with {self.graph.number_of_nodes()} nodes"
                   f"{', episodic memory enabled' if evolution else ''}{ablation_note}")

    def calibrate_choice(
        self,
        *,
        problem_text: str,
        choices: List[Dict],
        student_context: str,
        trace: Dict,
        initial_choice: str = "",
    ) -> Dict:
        return calibrate_choice_with_llm(
            self.llm,
            problem_text=problem_text,
            choices=choices,
            student_context=student_context,
            trace=trace,
            initial_choice=initial_choice,
        )

    def _load_graph(self, path: str) -> nx.DiGraph:
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            graph = nx.node_link_graph(data)
            logger.info(f"Loaded knowledge graph from {path}")
            return graph
        except FileNotFoundError:
            logger.error(f"Graph file not found: {path}")
            return nx.DiGraph()
    
    def reason(
        self,
        problem_text: str,
        problem_id: str = "unknown",
        concept_labels: Optional[List[str]] = None,
        student_context: str = "",
    ) -> ReasoningTrace:
        """完整推理流程（v0.4 支持情景记忆闭环 + 子目标路由）"""
        trace = ReasoningTrace(problem_id=problem_id, problem_text=problem_text)
        trace.ablation_config = self.ablation_config.to_dict()
        trace.student_context_used = bool(student_context)
        
        # === Stage 1: Controller — 感知 ===
        logger.info("=" * 50)
        logger.info(f"[PERCEPTION] Processing problem: {problem_text[:80]}...")
        
        if concept_labels:
            concepts = self.controller.perceive_with_concept_labels(
                problem_text,
                concept_labels,
                top_k=max(1, len(concept_labels)),
            )
        else:
            concepts = self.controller.perceive(problem_text, top_k=3)
        if not concepts:
            trace.final_answer = "无法识别相关概念"
            return trace
        
        trace.selected_concepts = [c[2] for c in concepts]
        logger.info(f"Matched concepts: {trace.selected_concepts}")
        
        concept_ids = [c[0] for c in concepts]
        
        # === Stage 1b: Controller — 规划 (v0.4: 含情景记忆检索) ===
        strategies = self.controller.plan(
            problem_text,
            concept_ids,
            student_context=student_context,
        )
        
        # 记录情景记忆命中 (v0.4)
        if hasattr(self.controller, '_last_episodic_hints'):
            trace.episodic_hints = self.controller._last_episodic_hints
            if trace.episodic_hints:
                logger.info(f"[EPISODIC-MEMORY] Retrieved {len(trace.episodic_hints)} familiar hints")
        
        if not strategies:
            trace.final_answer = "无可用战略"
            return trace
        
        # === Stage 1c: 子目标路由检测 (v0.4) ===
        multi_strategy_seq = self.controller.plan_multi_strategy(problem_text, concept_ids)
        
        if multi_strategy_seq and len(multi_strategy_seq) >= 2:
            # === v0.4 多战略串联执行 (Sub-goal Routing) ===
            return self._execute_multi_strategy(
                trace, problem_text, strategies, multi_strategy_seq, student_context
            )
        
        # === 标准单战略执行 ===
        strategy_id, strategy_data = self.controller.decide(strategies)
        
        if strategy_id is None:
            trace.final_answer = "战略选择失败"
            return trace
        
        trace.selected_strategy = strategy_data.get('name')
        trace.strategy_type = strategy_data.get('type', 'positive')
        
        # === Stage 2: Executor (v0.3 改进版 — 元认知监控+回溯) ===
        logger.info("=" * 50)
        logger.info(f"[EXECUTION] Strategy: {trace.selected_strategy} ({trace.strategy_type})")
        
        step_results, final_answer, final_answer_source, final_answer_reason, working_memory, strategic_shifts, backtrack_events = self.executor.execute(
            strategy_id, strategy_data, problem_text,
            student_context=student_context,
            controller=self.controller,
            all_strategies=strategies
        )

        trace.execution_steps = step_results
        trace.final_answer = final_answer
        trace.final_answer_source = final_answer_source
        trace.final_answer_reason = final_answer_reason
        trace.working_memory = working_memory.to_dict()
        trace.slips_occurred = [r['skill_name'] for r in step_results if r.get('slipped')]
        trace.generative_errors = [
            r['generative_error_info'] for r in step_results 
            if r.get('generative_error_info')
        ]
        
        # === v0.3 记录新事件 ===
        trace.strategic_shifts = strategic_shifts
        trace.backtrack_events = backtrack_events
        trace.memory_overload_events = working_memory._overload_events
        
        # === v0.4 记录内部检验失败 ===
        trace.sanity_check_failures = self.executor._sanity_check_failures.copy()
        self.executor._sanity_check_failures.clear()
        
        # === Summary ===
        logger.info("=" * 50)
        logger.info(f"[RESULT] Answer: {final_answer[:100]}...")
        if trace.slips_occurred:
            logger.info(f"[SLIPS] Errors at: {trace.slips_occurred}")
        if trace.sanity_check_failures:
            logger.info(f"[SANITY-CHECK] {len(trace.sanity_check_failures)} internal check failures")
        
        return trace
    
    def _execute_multi_strategy(self, trace: ReasoningTrace, problem_text: str,
                                all_strategies: List, strategy_sequence: List,
                                student_context: str = "") -> ReasoningTrace:
        """
        v0.4 多战略串联执行 (Sub-goal Routing)
        
        依次执行多个 L2 战略，每个战略执行完后将 WorkingMemory 状态
        带回 Controller 进行二次规划。
        
        流程:
        1. 执行 strategy_1 → 获得中间 WorkingMemory
        2. 带着 WorkingMemory 回到 Controller 进行二次规划
        3. 执行 strategy_2 → 更新 WorkingMemory
        4. ... 直到所有子目标完成
        """
        logger.info("=" * 50)
        logger.info(f"[SUB-GOAL-ROUTING] Executing {len(strategy_sequence)} strategies in sequence")
        
        all_step_results = []
        all_strategic_shifts = []
        all_backtrack_events = []
        working_memory = None
        
        strategy_names = []
        
        for goal_idx, (strat_id, strat_data) in enumerate(strategy_sequence[:self.max_sub_goals]):
            strat_name = strat_data.get('name', strat_id)
            strategy_names.append(strat_name)
            
            logger.info(f"\n[SUB-GOAL {goal_idx + 1}/{len(strategy_sequence)}] "
                       f"Strategy: {strat_name}")
            
            # 记录子目标路由
            trace.sub_goal_routing.append({
                'goal_index': goal_idx,
                'strategy_id': strat_id,
                'strategy_name': strat_name,
                'wm_variables_before': dict(working_memory.variables) if working_memory else {}
            })
            
            # 执行当前战略
            step_results, partial_answer, _, _, wm, shifts, backtracks = self.executor.execute(
                strat_id, strat_data, problem_text,
                student_context=student_context,
                controller=self.controller,
                all_strategies=all_strategies
            )

            # 如果是后续战略，继承前一个战略的 WorkingMemory 变量
            if working_memory is not None and wm is not None:
                # 将之前的变量合并到新的 WorkingMemory
                for var_name, var_value in working_memory.variables.items():
                    if var_name not in wm.variables:
                        wm.variables[var_name] = var_value

            working_memory = wm
            all_step_results.extend(step_results)
            all_strategic_shifts.extend(shifts)
            all_backtrack_events.extend(backtracks)

            logger.info(f"  [SUB-GOAL {goal_idx + 1}] Completed with "
                       f"{len(step_results)} steps, "
                       f"vars: {list(working_memory.variables.keys()) if working_memory else []}")

        # 生成最终答案
        if working_memory:
            final_answer, final_answer_source, final_answer_reason = self.executor._synthesize_answer(working_memory, problem_text)
        else:
            final_answer, final_answer_source, final_answer_reason = ("无法生成答案", "no_wm", "No working memory")
        
        # 填充 trace
        trace.selected_strategy = " → ".join(strategy_names)
        trace.strategy_type = "composite"
        trace.execution_steps = all_step_results
        trace.final_answer = final_answer
        trace.final_answer_source = final_answer_source
        trace.final_answer_reason = final_answer_reason
        trace.working_memory = working_memory.to_dict() if working_memory else {}
        trace.slips_occurred = [r['skill_name'] for r in all_step_results if r.get('slipped')]
        trace.generative_errors = [
            r['generative_error_info'] for r in all_step_results
            if r.get('generative_error_info')
        ]
        trace.strategic_shifts = all_strategic_shifts
        trace.backtrack_events = all_backtrack_events
        trace.memory_overload_events = working_memory._overload_events if working_memory else []
        
        # v0.4 记录
        trace.sanity_check_failures = self.executor._sanity_check_failures.copy()
        self.executor._sanity_check_failures.clear()
        
        logger.info("=" * 50)
        logger.info(f"[SUB-GOAL-ROUTING] All sub-goals complete. Answer: {final_answer[:100]}...")
        
        return trace
    
    def get_graph_stats(self) -> Dict:
        stats = {
            'total_nodes': self.graph.number_of_nodes(),
            'total_edges': self.graph.number_of_edges(),
            'layers': {}
        }
        
        for node, data in self.graph.nodes(data=True):
            layer = data.get('layer', 'unknown')
            if layer not in stats['layers']:
                stats['layers'][layer] = {'count': 0, 'examples': []}
            stats['layers'][layer]['count'] += 1
            if len(stats['layers'][layer]['examples']) < 3:
                stats['layers'][layer]['examples'].append(data.get('name', node))
        
        return stats
