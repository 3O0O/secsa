"""
SECSA Evolution Module (v0.3)
======================
实现五维演化机制：
1. Model Evolution (BKT 更新)
2. Context Evolution (情景记忆)
3. Prompt Evolution (Trigger 权重调整)
4. Tool Evolution (错误固化) — v0.3: 增加 LLM Entity Linking 去重
5. Architecture Evolution (认知组块)

Author: SECSA Team
Date: 2026-03-11
"""

import json
import logging
import re
import numpy as np
import networkx as nx
from datetime import datetime
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from collections import defaultdict
from secsa.legacy.kg_modules import KGEmbedder, KGReasoningEngine
from secsa.legacy.kg_config import KG_CONFIG
from secsa.paths import DEFAULT_DBE_GRAPH_PATH

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [SECSA-Evolution] - %(message)s')
logger = logging.getLogger("SECSAEvolution")


@dataclass
class EvolutionRecord:
    """演化记录"""
    timestamp: str
    evolution_type: str  # model / context / prompt / tool / architecture
    changes: List[Dict] = field(default_factory=list)
    
    def to_dict(self):
        return {
            "timestamp": self.timestamp,
            "type": self.evolution_type,
            "changes": self.changes
        }


class SECSAEvolution:
    """
    SECSA 演化引擎
    
    实现 Ψ (Evolution Function): Π_t → Π_{t+1}
    """
    
    def __init__(self, graph_path: str = None):
        if graph_path is None:
            graph_path = KG_CONFIG.get("output_file", DEFAULT_DBE_GRAPH_PATH)
        
        self.graph_path = graph_path
        self.graph = self._load_graph()
        self.embedder = KGEmbedder()
        self.llm = KGReasoningEngine()  # v0.3: 用于 Entity Linking 去重
        
        # 情景记忆存储
        self.episodic_memory: List[Dict] = []
        
        # 演化历史
        self.evolution_history: List[EvolutionRecord] = []
        
        # 统计信息
        self.stats = {
            "model_updates": 0,
            "errors_consolidated": 0,
            "chunks_created": 0
        }
        
        # L3 节点注册表（用于查重）
        self._build_l3_registry()
        
        logger.info(f"Evolution engine initialized with {self.graph.number_of_nodes()} nodes")
    
    def _load_graph(self) -> nx.DiGraph:
        try:
            with open(self.graph_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return nx.node_link_graph(data)
        except FileNotFoundError:
            logger.error(f"Graph file not found: {self.graph_path}")
            return nx.DiGraph()
    
    def _build_l3_registry(self):
        """构建 L3 节点注册表"""
        self.l3_registry = []
        for nid, data in self.graph.nodes(data=True):
            if data.get('layer') == 'L3':
                text = data.get('name', '')
                emb = self.embedder.encode_single(text)
                self.l3_registry.append({
                    'id': nid,
                    'text': text,
                    'embedding': emb,
                    'type': data.get('rule_type', 'positive')
                })
    
    def save_graph(self):
        """保存更新后的图谱"""
        data = nx.node_link_data(self.graph)
        
        def convert(o):
            if isinstance(o, np.float32): return float(o)
            if isinstance(o, np.int64): return int(o)
            if isinstance(o, np.ndarray): return o.tolist()
            raise TypeError
        
        with open(self.graph_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=convert)
        
        logger.info(f"Graph saved to {self.graph_path}")
    
    # ================================================================
    # 1. Model Evolution (BKT 更新)
    # ================================================================
    
    def model_evolution(self, feedback_signals: Dict) -> EvolutionRecord:
        """
        Model Evolution: 基于 BKT 更新 L3 节点的 mastery

        公式: mastery_{t+1} = mastery_t + α × (r - P(correct | mastery_t))
        """
        record = EvolutionRecord(
            timestamp=datetime.now().isoformat(),
            evolution_type="model"
        )

        mastery_updates = feedback_signals.get("mastery_updates", [])
        dedup_stats = feedback_signals.get("mastery_updates_dedup_stats")
        alpha = 0.1  # 学习率

        # 记录去重统计
        if dedup_stats:
            logger.info(f"[Model Evolution] Mastery updates: {dedup_stats['before']} raw → "
                       f"{dedup_stats['after']} unique skills (removed {dedup_stats['removed']} duplicates)")

        for update in mastery_updates:
            skill_id = update.get("skill_id")
            delta = update.get("delta", 0)
            update_count = update.get("count", 1)  # 记录原始更新次数

            if skill_id and self.graph.has_node(skill_id):
                old_mastery = self.graph.nodes[skill_id].get("mastery", 0.5)

                # BKT 风格更新
                new_mastery = old_mastery + alpha * delta
                new_mastery = max(0.01, min(0.99, new_mastery))  # 裁剪到 (0, 1)

                self.graph.nodes[skill_id]["mastery"] = new_mastery
                self.graph.nodes[skill_id]["last_update"] = datetime.now().isoformat()

                record.changes.append({
                    "node_id": skill_id,
                    "old_mastery": round(old_mastery, 4),
                    "new_mastery": round(new_mastery, 4),
                    "delta": round(delta, 4),
                    "source_count": update_count  # 记录这个 skill_id 被更新了多少次
                })

                self.stats["model_updates"] += 1

        if record.changes:
            logger.info(f"[Model Evolution] Updated {len(record.changes)} nodes")
            self.evolution_history.append(record)

        return record
    
    # ================================================================
    # 2. Context Evolution (情景记忆)
    # ================================================================
    
    def context_evolution(self, trace: 'ReasoningTrace', result: 'EvaluationResult') -> EvolutionRecord:
        """
        Context Evolution: 存储情景记忆，支持案例推理
        """
        record = EvolutionRecord(
            timestamp=datetime.now().isoformat(),
            evolution_type="context"
        )
        
        # 构建情景记忆条目
        episode = {
            "timestamp": datetime.now().isoformat(),
            "problem_id": trace.problem_id,
            "problem_text": trace.problem_text[:200],
            "concepts": trace.selected_concepts,
            "strategy": trace.selected_strategy,
            "strategy_type": trace.strategy_type,
            "is_correct": result.is_correct,
            "score": result.score,
            "step_count": len(trace.execution_steps),
            "slips": trace.slips_occurred
        }
        
        # 如果成功，标记为 "worked example"
        if result.is_correct and result.score > 0.8:
            episode["is_worked_example"] = True
            record.changes.append({
                "action": "store_worked_example",
                "problem_id": trace.problem_id
            })
            logger.info(f"[Context Evolution] Stored worked example: {trace.problem_id}")
        else:
            episode["is_worked_example"] = False
            record.changes.append({
                "action": "store_failure_case",
                "problem_id": trace.problem_id
            })
        
        self.episodic_memory.append(episode)
        
        # 限制记忆大小
        if len(self.episodic_memory) > 1000:
            self.episodic_memory = self.episodic_memory[-1000:]
        
        self.evolution_history.append(record)
        return record
    
    @staticmethod
    def _normalize_concept_name(name: str) -> str:
        normalized = str(name or "").strip().lower()
        normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
        return re.sub(r"\s+", " ", normalized).strip()

    def retrieve_similar_episodes(
        self,
        problem_text: str,
        top_k: int = 3,
        concepts: Optional[List[str]] = None,
        min_similarity: float = 0.35,
    ) -> List[Dict]:
        """
        检索相似的情景记忆。

        返回条目会附加 retrieval_score。原有 score 字段保留为该 episode 的
        评估得分，避免把“答题得分”误当作“题目相似度”使用。
        """
        if not self.episodic_memory:
            return []
        
        query_emb = self.embedder.encode_single(problem_text)
        query_concepts = {
            self._normalize_concept_name(concept)
            for concept in (concepts or [])
            if self._normalize_concept_name(concept)
        }
        
        scored = []
        for ep in self.episodic_memory:
            episode_concepts = {
                self._normalize_concept_name(concept)
                for concept in ep.get("concepts", [])
                if self._normalize_concept_name(concept)
            }
            if query_concepts and episode_concepts and query_concepts.isdisjoint(episode_concepts):
                continue
            ep_emb = self.embedder.encode_single(ep.get("problem_text", ""))
            sim = float(np.dot(query_emb, ep_emb))
            if sim < min_similarity:
                continue
            scored_episode = dict(ep)
            scored_episode["retrieval_score"] = sim
            scored.append((sim, scored_episode))
        
        scored.sort(key=lambda x: x[0], reverse=True)
        return [ep for _, ep in scored[:top_k]]
    
    # ================================================================
    # 3. Prompt Evolution (Trigger 权重调整)
    # ================================================================
    
    def prompt_evolution(self, feedback_signals: Dict) -> EvolutionRecord:
        """
        Prompt Evolution: 调整 S- 的 Trigger 权重
        
        当 S- 被激活但导致负反馈时，降低该 Trigger 的吸引力
        """
        record = EvolutionRecord(
            timestamp=datetime.now().isoformat(),
            evolution_type="prompt"
        )
        
        trigger_adj = feedback_signals.get("trigger_adjustment")
        
        if trigger_adj and trigger_adj.get("action") == "decrease_weight":
            strategy_name = trigger_adj.get("strategy")
            
            # 找到对应的 L2 节点
            for nid, data in self.graph.nodes(data=True):
                if data.get('layer') == 'L2' and data.get('name') == strategy_name:
                    old_mastery = data.get('mastery', 0.5)
                    
                    # 提升 mastery = 降低被诱导的概率
                    # (因为 S- 的吸引力 = trigger_score × (1.2 - mastery))
                    new_mastery = min(0.99, old_mastery + 0.1)
                    
                    self.graph.nodes[nid]["mastery"] = new_mastery
                    
                    record.changes.append({
                        "node_id": nid,
                        "strategy": strategy_name,
                        "old_mastery": round(old_mastery, 4),
                        "new_mastery": round(new_mastery, 4),
                        "effect": "decreased_trigger_attraction"
                    })
                    
                    logger.info(f"[Prompt Evolution] Adjusted S- '{strategy_name}' mastery: {old_mastery:.2f} → {new_mastery:.2f}")
                    break
        
        if record.changes:
            self.evolution_history.append(record)
        
        return record
    
    # ================================================================
    # 4. Tool Evolution (错误固化)
    # ================================================================
    
    def tool_evolution(self, feedback_signals: Dict) -> EvolutionRecord:
        """
        Tool Evolution: 将生成式错误固化为永久的 R- 节点
        
        v0.3 改进: 引入 LLM Entity Linking / Deduplication
        在决定新建 Trap 前，不仅对比 Embedding，还把 top-3 相似的现有 Trap
        连同新生成的错误一起发给 LLM 做物理本质等价性判断。
        """
        record = EvolutionRecord(
            timestamp=datetime.now().isoformat(),
            evolution_type="tool"
        )
        
        consolidation = feedback_signals.get("error_consolidation")
        
        if not consolidation:
            return record
        
        errors = consolidation.get("errors", [])
        error_step_index = consolidation.get("error_step_index")
        
        for error_info in errors:
            skill_name = error_info.get("skill_name", "Unknown")
            error_desc = error_info.get("error_description", "")
            
            if not error_desc:
                continue
            
            # 检查是否已存在类似的 R-
            error_emb = self.embedder.encode_single(error_desc)
            
            # === v0.3: 收集 top-3 相似候选 ===
            candidates = []
            for entry in self.l3_registry:
                if entry['type'] == 'negative':
                    sim = float(np.dot(entry['embedding'], error_emb))
                    candidates.append((sim, entry))
            
            candidates.sort(key=lambda x: x[0], reverse=True)
            top_candidates = candidates[:3]
            
            # === v0.3: 分级去重判断 ===
            is_duplicate = False
            duplicate_of = None
            
            if top_candidates and top_candidates[0][0] > 0.95:
                # Embedding 相似度极高 (>0.95)，直接判定为重复
                is_duplicate = True
                duplicate_of = top_candidates[0][1]
            elif top_candidates and top_candidates[0][0] > 0.75:
                # 中等相似度 (0.75-0.95)，使用 LLM Entity Linking 二次判定
                is_duplicate, duplicate_of = self._llm_entity_linking(
                    error_desc, top_candidates
                )
            # else: 相似度 < 0.75，认为是全新错误
            
            if is_duplicate and duplicate_of:
                record.changes.append({
                    "action": "skip_duplicate",
                    "error": error_desc[:50],
                    "similar_to": duplicate_of['id'],
                    "dedup_method": "llm_entity_linking" if top_candidates[0][0] <= 0.95 else "embedding_threshold"
                })
                logger.info(f"[Tool Evolution] Duplicate detected: '{error_desc[:30]}' ≈ '{duplicate_of['id']}'")
                continue
            
            # 创建新的 R- 节点
            trap_id = f"L3_ERR_{len([n for n in self.graph.nodes() if n.startswith('L3_ERR')])}"
            
            self.graph.add_node(
                trap_id,
                layer='L3',
                name=error_desc,
                rule_type='negative',
                mastery=0.0,
                created_at=datetime.now().isoformat(),
                source='error_consolidation'
            )
            
            # 注册到 L3 registry
            self.l3_registry.append({
                'id': trap_id,
                'text': error_desc,
                'embedding': error_emb,
                'type': 'negative'
            })
            
            # 找到对应的正向技能并建立 CONFLICTS_WITH 边
            for nid, data in self.graph.nodes(data=True):
                if data.get('layer') == 'L3' and data.get('name') == skill_name:
                    self.graph.add_edge(nid, trap_id, relation='CONFLICTS_WITH')
                    break
            
            record.changes.append({
                "action": "create_trap",
                "trap_id": trap_id,
                "error": error_desc[:50],
                "skill": skill_name
            })
            
            self.stats["errors_consolidated"] += 1
            logger.info(f"[Tool Evolution] Consolidated error: {error_desc[:50]}...")
        
        if record.changes:
            self.evolution_history.append(record)
        
        return record
    
    def _llm_entity_linking(self, new_error: str, candidates: List[Tuple]) -> Tuple[bool, Optional[Dict]]:
        """
        v0.3 LLM Entity Linking / Deduplication
        
        将新错误与 top-3 相似的现有 Trap 一起发给 LLM，
        判断它们在物理本质上是否等价。
        
        Returns:
            (is_duplicate, matching_entry_or_none)
        """
        candidate_descs = []
        for i, (sim, entry) in enumerate(candidates):
            candidate_descs.append(f"  候选{i+1} (ID: {entry['id']}, 相似度: {sim:.3f}): {entry['text']}")
        
        candidates_text = "\n".join(candidate_descs)
        
        prompt = f"""你是一个物理教育专家。请判断以下新发现的学生错误与已有的错误库中的条目，在物理本质上是否完全等价。

新错误: {new_error}

已有错误库中的相似条目:
{candidates_text}

判断标准：
- 如果新错误和某个候选在物理概念层面描述的是同一类错误（即使措辞不同），则为"等价"
- 如果它们虽然相关但描述的是不同物理机制下的不同错误，则为"不等价"

请以 JSON 格式输出：
{{
    "is_equivalent": true/false,
    "matching_candidate": 1/2/3 或 null,
    "reason": "简短说明"
}}

只输出 JSON。"""
        
        try:
            import re
            response = self.llm._call(prompt)
            response = re.sub(r'```json\s*', '', response)
            response = re.sub(r'```\s*', '', response)
            data = json.loads(response.strip())
            
            if data.get("is_equivalent") and data.get("matching_candidate"):
                idx = data["matching_candidate"] - 1  # 转为 0-based
                if 0 <= idx < len(candidates):
                    logger.info(f"[LLM-EntityLink] Equivalent: '{new_error[:30]}' ≈ candidate {idx+1}, reason: {data.get('reason', '')}")
                    return True, candidates[idx][1]
            
            return False, None
        except Exception as e:
            logger.warning(f"[LLM-EntityLink] Failed: {e}, falling back to embedding-only")
            # 失败时退回 embedding 阈值判断
            if candidates and candidates[0][0] > 0.85:
                return True, candidates[0][1]
            return False, None
    
    # ================================================================
    # 5. Architecture Evolution (认知组块)
    # ================================================================
    
    def architecture_evolution(self) -> EvolutionRecord:
        """
        Architecture Evolution: 检测高频成功路径并创建认知组块
        
        监控高频且成功的 L3 序列，将其封装为新的 L2 节点
        """
        record = EvolutionRecord(
            timestamp=datetime.now().isoformat(),
            evolution_type="architecture"
        )
        
        # 统计成功路径
        path_counts = defaultdict(int)
        
        for episode in self.episodic_memory:
            if episode.get("is_worked_example"):
                # 用 strategy + step_count 作为路径标识
                path_key = f"{episode.get('strategy')}_{episode.get('step_count')}"
                path_counts[path_key] += 1
        
        # 找到高频路径
        CHUNK_THRESHOLD = 5  # 出现 5 次以上考虑组块
        
        for path_key, count in path_counts.items():
            if count >= CHUNK_THRESHOLD:
                # 检查是否已经组块过
                strategy_name = path_key.split('_')[0]
                
                # 创建组块（简化实现：标记该策略为"已熟练"）
                for nid, data in self.graph.nodes(data=True):
                    if data.get('layer') == 'L2' and data.get('name') == strategy_name:
                        if not data.get('is_chunked'):
                            self.graph.nodes[nid]['is_chunked'] = True
                            self.graph.nodes[nid]['chunk_count'] = count
                            self.graph.nodes[nid]['mastery'] = min(0.95, data.get('mastery', 0.5) + 0.2)
                            
                            record.changes.append({
                                "action": "create_chunk",
                                "strategy": strategy_name,
                                "frequency": count
                            })
                            
                            self.stats["chunks_created"] += 1
                            logger.info(f"[Architecture Evolution] Chunked strategy: {strategy_name} (freq={count})")
                        break
        
        if record.changes:
            self.evolution_history.append(record)
        
        return record
    
    # ================================================================
    # 主演化函数
    # ================================================================
    
    def evolve(self, trace: 'ReasoningTrace', result: 'EvaluationResult') -> Dict:
        """
        执行完整的演化循环
        
        Ψ: Π_t → Π_{t+1}
        
        Returns:
            演化报告
        """
        feedback = result.feedback_signals
        
        logger.info("=" * 50)
        logger.info("[EVOLUTION] Starting evolution cycle...")
        
        # 1. Model Evolution
        model_record = self.model_evolution(feedback)
        
        # 2. Context Evolution
        context_record = self.context_evolution(trace, result)
        
        # 3. Prompt Evolution
        prompt_record = self.prompt_evolution(feedback)
        
        # 4. Tool Evolution
        tool_record = self.tool_evolution(feedback)
        
        # 5. Architecture Evolution (定期执行)
        arch_record = None
        if len(self.episodic_memory) % 10 == 0:  # 每 10 次检查一次
            arch_record = self.architecture_evolution()
        
        # 保存图谱
        self.save_graph()
        
        report = {
            "timestamp": datetime.now().isoformat(),
            "evolution_records": {
                "model": model_record.to_dict() if model_record.changes else None,
                "context": context_record.to_dict() if context_record.changes else None,
                "prompt": prompt_record.to_dict() if prompt_record.changes else None,
                "tool": tool_record.to_dict() if tool_record.changes else None,
                "architecture": arch_record.to_dict() if arch_record and arch_record.changes else None
            },
            "stats": self.stats
        }
        
        logger.info(f"[EVOLUTION] Cycle complete. Stats: {self.stats}")
        
        return report
    
    def get_evolution_summary(self) -> Dict:
        """获取演化摘要"""
        return {
            "total_evolutions": len(self.evolution_history),
            "episodic_memory_size": len(self.episodic_memory),
            "worked_examples": sum(1 for ep in self.episodic_memory if ep.get("is_worked_example")),
            "stats": self.stats,
            "recent_evolutions": [r.to_dict() for r in self.evolution_history[-5:]]
        }


#
