"""Reasoning state objects for the SECSA cognitive student agent."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import logging
import random
import re
from typing import Dict, List, Optional

logger = logging.getLogger("SECSAReasoner")

@dataclass
class ReasonerAblationConfig:
    """Controlled switches for paper ablation experiments."""

    disable_episodic_memory: bool = False
    disable_negative_strategies: bool = False
    disable_working_memory_decay: bool = False
    disable_trigger_hybrid_matching: bool = False

    @classmethod
    def from_dict(cls, data):
        if isinstance(data, cls):
            return data
        data = data or {}
        return cls(
            disable_episodic_memory=bool(data.get("disable_episodic_memory", False)),
            disable_negative_strategies=bool(data.get("disable_negative_strategies", False)),
            disable_working_memory_decay=bool(data.get("disable_working_memory_decay", False)),
            disable_trigger_hybrid_matching=bool(data.get("disable_trigger_hybrid_matching", False)),
        )

    def to_dict(self):
        return {
            "disable_episodic_memory": self.disable_episodic_memory,
            "disable_negative_strategies": self.disable_negative_strategies,
            "disable_working_memory_decay": self.disable_working_memory_decay,
            "disable_trigger_hybrid_matching": self.disable_trigger_hybrid_matching,
        }

    def is_active(self) -> bool:
        return any(self.to_dict().values())


@dataclass
class WorkingMemory:
    """
    有限容量工作记忆 (Resource-Bounded Working Memory)
    
    基于米勒定律 (7±2 组块) 实现容量限制与时间衰减：
    - capacity: 最大可保持的活跃变量/步骤数
    - decay_rate: 每新增一步后，旧条目的遗忘概率增量
    - fuzzy_probability: 当变量衰减后，产生模糊/错误回忆的概率
    
    这使得 Agent 在题目步骤过多时会自然产生认知过载 (Cognitive Overload)
    导致的 Slip，而非仅依赖强制骰子。
    """
    problem_text: str
    student_context: str = ""
    variables: Dict[str, str] = field(default_factory=dict)  # 中间变量
    completed_steps: List[Dict] = field(default_factory=list)  # 已完成步骤
    
    # === v0.3 有限容量参数 ===
    capacity: int = 5  # Miller's Law: 7±2, 取保守值 5
    decay_rate: float = 0.15  # 每多一步，旧变量遗忘概率 +15%
    fuzzy_probability: float = 0.3  # 衰减后产生模糊回忆的概率
    decay_enabled: bool = True
    
    # 内部追踪
    _decayed_variables: Dict[str, str] = field(default_factory=dict)  # 已衰减的变量原始值
    _overload_events: List[str] = field(default_factory=list)  # 记录发生的认知过载事件
    
    def add_step_result(self, step_name: str, result: str, variables: Dict = None):
        """添加步骤执行结果，并触发衰减检查"""
        self.completed_steps.append({
            "step": step_name,
            "result": result,
            "variables": variables or {}
        })
        if variables:
            # === v0.4 变量值正则清洗 ===
            cleaned = {k: self._sanitize_variable_value(v) for k, v in variables.items()}
            self.variables.update(cleaned)
        
        # === v0.3 触发记忆衰减 ===
        if self.decay_enabled:
            self._apply_memory_decay()
    
    @staticmethod
    def _sanitize_variable_value(value: str) -> str:
        """
        v0.4 变量值正则清洗
        
        剥离自然语言描述、非法字符和单位标注，
        确保变量值可被 SymPy 安全解析。
        
        例:
          "约等于 10N"   → "10"
          "3.14 m/s"     → "3.14"
          "F = 10 牛顿"  → "10"
          "2*pi*r"        → "2*pi*r"  (保留数学表达式)
        """
        if not isinstance(value, str):
            return str(value)
        
        original = value.strip()
        
        # 1. 移除中文描述前缀 (如 "约等于", "大约", "等于")
        value = re.sub(r'^[约大概等于≈≈]+\s*', '', value.strip())
        
        # 2. 移除物理单位 (中英文)
        unit_pattern = (
            r'\s*'
            r'(N|kg|m|s|A|V|T|C|J|W|Pa|Hz|Ω|mol|K|rad|°|'
            r'牛顿?|千克|米|秒|安培?|伏特?|特斯拉?|库仑?|焦耳?|瓦特?|帕斯卡?|'
            r'赫兹|欧姆|摩尔|开尔文?|弧度|度|'
            r'm/s|m/s²|m/s\^2|kg·m/s|N/m|J/s|'
            r'm\.s\^?-1|m\.s\^?-2)'
            r'\s*$'
        )
        value = re.sub(unit_pattern, '', value, flags=re.IGNORECASE)
        
        # 3. 如果清洗后为空或纯非数学字符，尝试提取数值
        value = value.strip()
        if not value or not re.search(r'[0-9a-zA-Z_.*/+\-^()]', value):
            numbers = re.findall(r'[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?', original)
            if numbers:
                return numbers[0]
            return original  # 无法清洗，返回原始值
        
        return value
    
    def _apply_memory_decay(self):
        """
        记忆衰减机制：
        当步骤数超过 capacity 时，较早的变量有概率发生遗忘或模糊化。
        遗忘概率 = decay_rate × (step_index_distance / capacity)
        """
        n_steps = len(self.completed_steps)
        if n_steps <= self.capacity:
            return
        
        # 超出容量的步骤数
        overflow = n_steps - self.capacity
        
        # 对早期步骤的变量进行衰减
        for i in range(min(overflow, len(self.completed_steps) - 1)):
            step = self.completed_steps[i]
            step_vars = step.get("variables", {})
            
            for var_name, var_value in step_vars.items():
                if var_name in self._decayed_variables:
                    continue  # 已经衰减过
                
                # 衰减概率随距离增加
                distance = n_steps - i
                forget_prob = self.decay_rate * (distance / self.capacity)
                forget_prob = min(forget_prob, 0.8)  # 上限 80%
                
                if random.random() < forget_prob:
                    # 发生遗忘
                    self._decayed_variables[var_name] = var_value  # 保存原始值
                    
                    if random.random() < self.fuzzy_probability:
                        # 模糊回忆：产生近似但错误的值
                        fuzzy_value = self._generate_fuzzy_value(var_name, var_value)
                        self.variables[var_name] = fuzzy_value
                        event = f"变量 '{var_name}' 发生模糊回忆: '{var_value}' → '{fuzzy_value}'"
                    else:
                        # 完全遗忘：从工作记忆中删除
                        if var_name in self.variables:
                            del self.variables[var_name]
                        event = f"变量 '{var_name}' 已从工作记忆中遗忘"
                    
                    self._overload_events.append(event)
                    logger.info(f"  [MEMORY-DECAY] {event}")
    
    def _generate_fuzzy_value(self, var_name: str, original_value: str) -> str:
        """
        生成模糊回忆值：
        - 数值型：添加小扰动
        - 公式型：交换符号或丢失项
        """
        import re as _re
        
        # 尝试提取数值
        numbers = _re.findall(r'[-+]?\d*\.?\d+', original_value)
        if numbers:
            # 数值型：随机扰动一个数字
            target = random.choice(numbers)
            try:
                num = float(target)
                # 扰动幅度 10%-50%
                perturbation = num * random.uniform(0.1, 0.5) * random.choice([-1, 1])
                fuzzy_num = num + perturbation
                if fuzzy_num == int(fuzzy_num):
                    fuzzy_num = int(fuzzy_num)
                return original_value.replace(target, str(round(fuzzy_num, 2)), 1)
            except ValueError:
                pass
        
        # 公式型：丢失最后一个符号项 (简化模拟)
        if len(original_value) > 3:
            # 随机截断一小部分
            cut_point = max(2, len(original_value) - random.randint(1, 3))
            return original_value[:cut_point]
        
        return original_value + "(?)"
    
    def get_context_for_next_step(self) -> str:
        """
        生成下一步的上下文
        
        v0.3 改进：只呈现工作记忆窗口内的步骤，
        模拟人类"只记得最近几步"的认知特征。
        """
        context_parts = [f"题目: {self.problem_text[:500]}"]
        if self.student_context:
            context_parts.append(f"\n学生画像:\n{self.student_context[:1500]}")
        
        if self.completed_steps:
            # === v0.3: 只展示最近 capacity 步 ===
            visible_steps = self.completed_steps[-self.capacity:]
            start_index = max(0, len(self.completed_steps) - self.capacity)
            
            if start_index > 0:
                context_parts.append(f"\n（前 {start_index} 步的细节已模糊）")
            
            context_parts.append("\n已完成的步骤:")
            for i, step in enumerate(visible_steps):
                actual_index = start_index + i + 1
                context_parts.append(f"  Step {actual_index} ({step['step']}): {step['result']}")
        
        if self.variables:
            context_parts.append(f"\n当前已知量: {json.dumps(self.variables, ensure_ascii=False)}")
        
        return "\n".join(context_parts)
    
    def get_cognitive_load(self) -> float:
        """
        计算当前认知负荷 (0-1)
        用于元认知监控中的战略偏离概率计算
        """
        n_steps = len(self.completed_steps)
        n_vars = len(self.variables)
        load = (n_steps + n_vars * 0.5) / (self.capacity * 2)
        return min(1.0, max(0.0, load))
    
    def has_overload_events(self) -> bool:
        """是否发生过认知过载事件"""
        return len(self._overload_events) > 0
    
    def to_dict(self) -> Dict:
        return {
            "variables": self.variables,
            "completed_steps": self.completed_steps,
            "capacity": self.capacity,
            "decay_enabled": self.decay_enabled,
            "student_context_used": bool(self.student_context),
            "overload_events": self._overload_events,
            "decayed_variables": self._decayed_variables,
            "cognitive_load": self.get_cognitive_load()
        }


@dataclass
class StepOutput:
    """
    结构化步骤输出
    用于限制 LLM 自我纠错
    """
    thought: str  # 思考过程
    intermediate_result: str  # 中间结果（公式或数值）
    extracted_variables: Dict[str, str]  # 提取的变量
    is_aware_of_error: bool = False  # 是否意识到错误（应始终为 False）
    
    @classmethod
    def from_json(cls, json_str: str) -> 'StepOutput':
        """从 JSON 字符串解析"""
        try:
            # 清理可能的 markdown 标记
            json_str = re.sub(r'```json\s*', '', json_str)
            json_str = re.sub(r'```\s*', '', json_str)
            data = json.loads(json_str.strip())
            return cls(
                thought=data.get("thought", ""),
                intermediate_result=data.get("intermediate_result", ""),
                extracted_variables=data.get("extracted_variables", {}),
                is_aware_of_error=data.get("is_aware_of_error", False)
            )
        except:
            # 解析失败时的回退
            return cls(thought="", intermediate_result=json_str, extracted_variables={})


@dataclass
class ReasoningTrace:
    """推理轨迹记录"""
    problem_id: str
    problem_text: str
    selected_concepts: List[str] = field(default_factory=list)
    selected_strategy: Optional[str] = None
    strategy_type: str = "positive"
    execution_steps: List[Dict] = field(default_factory=list)
    working_memory: Optional[Dict] = None
    final_answer: str = ""
    slips_occurred: List[str] = field(default_factory=list)
    generative_errors: List[Dict] = field(default_factory=list)  # 记录生成式错误，用于后续固化
    
    # === v0.3 新增字段 ===
    strategic_shifts: List[Dict] = field(default_factory=list)  # 战略偏离记录
    backtrack_events: List[Dict] = field(default_factory=list)  # 回溯事件记录
    memory_overload_events: List[str] = field(default_factory=list)  # 认知过载事件
    
    # === v0.4 新增字段 ===
    episodic_hints: List[Dict] = field(default_factory=list)  # 情景记忆检索命中记录
    sub_goal_routing: List[Dict] = field(default_factory=list)  # 子目标路由记录
    sanity_check_failures: List[Dict] = field(default_factory=list)  # 内部一致性检验失败记录
    ablation_config: Dict = field(default_factory=dict)  # 论文消融配置记录
    student_context_used: bool = False  # 是否使用学生历史画像

    # === v0.5.1 新增字段 ===
    final_answer_source: str = ""  # 答案来源 (如 "latest_direction_var", "single_var" 等)
    final_answer_reason: str = ""  # 答案选择的理由
    
    def to_dict(self):
        return {
            "problem_id": self.problem_id,
            "problem_text": self.problem_text[:200] + "...",
            "selected_concepts": self.selected_concepts,
            "selected_strategy": self.selected_strategy,
            "strategy_type": self.strategy_type,
            "execution_steps": self.execution_steps,
            "working_memory": self.working_memory,
            "final_answer": self.final_answer,
            "final_answer_source": self.final_answer_source,
            "final_answer_reason": self.final_answer_reason,
            "slips_occurred": self.slips_occurred,
            "generative_errors": self.generative_errors,
            "strategic_shifts": self.strategic_shifts,
            "backtrack_events": self.backtrack_events,
            "memory_overload_events": self.memory_overload_events,
            "episodic_hints": self.episodic_hints,
            "sub_goal_routing": self.sub_goal_routing,
            "sanity_check_failures": self.sanity_check_failures,
            "ablation_config": self.ablation_config,
            "student_context_used": self.student_context_used,
        }
