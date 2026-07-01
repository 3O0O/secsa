"""Controller layer for SECSA perception, planning, and strategy choice."""

from __future__ import annotations

from collections import Counter
import logging
import random
import re
from typing import Dict, List, Tuple

import networkx as nx
import numpy as np

from secsa.reasoning.state import ReasonerAblationConfig, WorkingMemory
from secsa.legacy.kg_modules import KGEmbedder

logger = logging.getLogger("SECSAReasoner")

class HybridMatcher:
    """
    BM25 + Embedding 混合匹配器
    解决短 Trigger 词汇在稠密向量中被稀释的问题
    """
    
    def __init__(self, embedder: KGEmbedder, bm25_weight: float = 0.4):
        self.embedder = embedder
        self.bm25_weight = bm25_weight
        self.embed_weight = 1.0 - bm25_weight
    
    def tokenize(self, text: str) -> List[str]:
        """简单分词（中英文混合）"""
        # 中文按字符，英文按单词
        tokens = []
        current_word = []
        for char in text:
            if '\u4e00' <= char <= '\u9fff':
                if current_word:
                    tokens.append(''.join(current_word).lower())
                    current_word = []
                tokens.append(char)
            elif char.isalnum():
                current_word.append(char)
            else:
                if current_word:
                    tokens.append(''.join(current_word).lower())
                    current_word = []
        if current_word:
            tokens.append(''.join(current_word).lower())
        return tokens
    
    def bm25_score(self, query: str, document: str, k1: float = 1.5, b: float = 0.75) -> float:
        """计算 BM25 分数"""
        query_tokens = self.tokenize(query)
        doc_tokens = self.tokenize(document)
        
        if not query_tokens or not doc_tokens:
            return 0.0
        
        doc_freq = Counter(doc_tokens)
        doc_len = len(doc_tokens)
        avg_doc_len = doc_len  # 单文档简化
        
        score = 0.0
        for term in query_tokens:
            if term in doc_freq:
                tf = doc_freq[term]
                # IDF 简化为 1（单文档场景）
                idf = 1.0
                numerator = tf * (k1 + 1)
                denominator = tf + k1 * (1 - b + b * doc_len / avg_doc_len)
                score += idf * numerator / denominator
        
        # 归一化到 [0, 1]
        max_possible = len(query_tokens) * (k1 + 1) / (1 + k1 * (1 - b))
        return min(score / max_possible, 1.0) if max_possible > 0 else 0.0
    
    def hybrid_match(self, query: str, target: str) -> float:
        """
        混合匹配分数
        
        Args:
            query: 查询文本（如题目）
            target: 目标文本（如 Trigger 关键词）
        """
        # BM25 分数（词汇匹配）
        bm25 = self.bm25_score(target, query)  # 注意：用 target 作为 query 检索 document
        
        # Embedding 分数（语义匹配）
        query_emb = self.embedder.encode_single(query)
        target_emb = self.embedder.encode_single(target)
        embed_sim = float(np.dot(query_emb, target_emb))
        embed_sim = max(0, embed_sim)  # 裁剪负值
        
        # 混合
        return self.bm25_weight * bm25 + self.embed_weight * embed_sim

    def embedding_match(self, query: str, target: str) -> float:
        """Dense-only semantic match used by the no-hybrid-trigger ablation."""
        query_emb = self.embedder.encode_single(query)
        target_emb = self.embedder.encode_single(target)
        return max(0.0, float(np.dot(query_emb, target_emb)))


class SECSAController:
    """
    控制层 (Controller): 宏观规划与意图选择
    
    v0.4 改进:
    - 支持接入 SECSAEvolution 的情景记忆，为相似成功案例的战略附加熟悉度权重
    - plan 输出可为战略序列（支持子目标路由）
    """
    
    def __init__(self, graph: nx.DiGraph, embedder: KGEmbedder, evolution=None,
                 ablation_config: ReasonerAblationConfig = None):
        self.graph = graph
        self.embedder = embedder
        self.matcher = HybridMatcher(embedder, bm25_weight=0.4)
        self.exploration_rate = 0.1
        self.ablation_config = ablation_config or ReasonerAblationConfig()
        
        # === v0.4 情景记忆接入 ===
        self.evolution = evolution  # SECSAEvolution 实例（可选）
        self.familiarity_bonus = 0.35  # 熟悉度权重加成
        
    def perceive(self, problem_text: str, top_k: int = 3) -> List[Tuple[str, float, str]]:
        """感知阶段: 将问题映射到 L1 概念层"""
        problem_emb = self.embedder.encode_single(problem_text)
        
        l1_nodes = [
            (nid, self.graph.nodes[nid]) 
            for nid, data in self.graph.nodes(data=True) 
            if data.get('layer') == 'L1'
        ]
        
        if not l1_nodes:
            logger.warning("No L1 nodes found in graph!")
            return []
        
        scored_concepts = []
        for nid, data in l1_nodes:
            concept_text = f"{data.get('name', '')} {data.get('definition', '')}"
            concept_emb = self.embedder.encode_single(concept_text)
            sim = float(np.dot(problem_emb, concept_emb))
            
            mastery = data.get('mastery', 0.5)
            weighted_score = sim * (0.5 + 0.5 * mastery)
            
            scored_concepts.append((nid, weighted_score, data.get('name', nid)))
        
        scored_concepts.sort(key=lambda x: x[1], reverse=True)
        return scored_concepts[:top_k]

    @staticmethod
    def _normalize_concept_label(label: str) -> str:
        normalized = str(label or "").strip().lower()
        normalized = re.sub(r"[^a-z0-9]+", " ", normalized)
        return re.sub(r"\s+", " ", normalized).strip()

    @staticmethod
    def _choice_free_problem_text(problem_text: str) -> str:
        """Remove visible option blocks for misconception-trigger matching."""
        text = str(problem_text or "")
        markers = ["\nChoices:", "\n选项:", "\nOptions:"]
        cut_points = [text.find(marker) for marker in markers if text.find(marker) >= 0]
        if cut_points:
            choice_start = min(cut_points)
            trailing = text[choice_start:]
            hint_match = re.search(r"\n\s*(Hint|提示)\s*:", trailing, flags=re.IGNORECASE)
            if hint_match:
                return (text[:choice_start] + "\n" + trailing[hint_match.start():]).strip()
            return text[:choice_start].strip()
        return text

    @classmethod
    def _trigger_lexical_evidence(cls, problem_text: str, trigger: str) -> Tuple[float, List[str]]:
        """Return explicit trigger evidence from the stem/hint, excluding visible choices."""

        normalized_problem = cls._normalize_concept_label(problem_text)
        if not normalized_problem or not trigger:
            return 0.0, []

        trigger_terms = [
            term.strip()
            for term in re.split(r"[,;；，/]+", str(trigger))
            if term.strip()
        ]
        matches: List[str] = []
        score = 0.0
        for raw_term in trigger_terms:
            normalized_term = cls._normalize_concept_label(raw_term)
            if not normalized_term:
                continue
            tokens = normalized_term.split()
            if len(tokens) >= 2:
                if normalized_term in normalized_problem:
                    matches.append(raw_term)
                    score += 0.45
                continue
            token = tokens[0]
            if len(token) < 3:
                continue
            if re.search(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", normalized_problem):
                matches.append(raw_term)
                score += 0.3

        return min(score, 1.0), matches

    @classmethod
    def _student_kc_evidence(cls, student_context: str) -> Dict[str, Dict[str, float]]:
        """Parse the harness student-context KC summary without using hidden labels."""

        evidence: Dict[str, Dict[str, float]] = {}
        for line in str(student_context or "").splitlines():
            match = re.match(
                r"\s*-\s*(?P<label>[^:]+):\s*"
                r"(?P<correct>\d+)\s*/\s*(?P<attempts>\d+)\s+correct"
                r"(?:,\s*accuracy=(?P<accuracy>[0-9.]+|unknown))?",
                line.strip(),
            )
            if not match:
                continue
            label = cls._normalize_concept_label(match.group("label"))
            if not label:
                continue
            attempts = int(match.group("attempts"))
            correct = int(match.group("correct"))
            accuracy_text = match.group("accuracy")
            if accuracy_text and accuracy_text != "unknown":
                accuracy = float(accuracy_text)
            else:
                accuracy = (correct / attempts) if attempts else 0.0
            evidence[label] = {
                "attempts": float(attempts),
                "correct": float(correct),
                "accuracy": float(accuracy),
            }
        return evidence

    @classmethod
    def _has_weak_direct_kc_evidence(cls, concept_name: str, student_context: str) -> bool:
        """Whether prior visible history shows weak mastery for this exact KC."""

        concept = cls._normalize_concept_label(concept_name)
        if not concept:
            return False
        for label, stats in cls._student_kc_evidence(student_context).items():
            is_direct = label == concept or label in concept or concept in label
            if not is_direct or stats.get("attempts", 0.0) <= 0:
                continue
            if stats.get("correct", 0.0) == 0 or stats.get("accuracy", 1.0) <= 0.35:
                return True
        return False

    def perceive_with_concept_labels(
        self,
        problem_text: str,
        concept_labels: List[str],
        top_k: int = 3,
    ) -> List[Tuple[str, float, str]]:
        """Anchor perception with dataset KC labels.

        DBE-KT22 already provides the target knowledge components.  When a
        label resolves into the graph we keep that anchor tight instead of
        padding with nearby semantic concepts, because those helper concepts
        can turn a single-KC multiple-choice item into an unrelated composite
        reasoning path.
        """
        normalized_labels = [
            self._normalize_concept_label(label)
            for label in concept_labels
            if self._normalize_concept_label(label)
        ]
        if not normalized_labels:
            return self.perceive(problem_text, top_k=top_k)

        l1_nodes = [
            (nid, self.graph.nodes[nid])
            for nid, data in self.graph.nodes(data=True)
            if data.get('layer') == 'L1'
        ]

        anchored: List[Tuple[str, float, str]] = []
        seen_ids = set()
        for label in normalized_labels:
            exact_matches = []
            soft_matches = []
            for nid, data in l1_nodes:
                name = str(data.get('name', nid))
                normalized_name = self._normalize_concept_label(name)
                if normalized_name == label:
                    exact_matches.append((nid, data))
                elif label and (label in normalized_name or normalized_name in label):
                    soft_matches.append((nid, data))

            for nid, data in exact_matches + soft_matches:
                if nid in seen_ids:
                    continue
                anchored.append((nid, 1.0, data.get('name', nid)))
                seen_ids.add(nid)
                break

        if not anchored:
            return self.perceive(problem_text, top_k=top_k)

        return anchored[:top_k]
    
    def plan(
        self,
        problem_text: str,
        concept_ids: List[str],
        student_context: str = "",
    ) -> List[Tuple[str, float, dict]]:
        """
        规划阶段: 计算各战略的吸引力
        
        改进:
        - 使用 BM25 + Embedding 混合匹配 Trigger
        - [v0.4] 检索情景记忆，为相似成功案例使用过的战略附加熟悉度权重
        """
        problem_emb = self.embedder.encode_single(problem_text)
        
        # === v0.4 检索情景记忆中的成功案例 ===
        familiar_strategies = {}  # strategy_name -> bonus_weight
        episodic_hints = []
        concept_names = [
            str(self.graph.nodes.get(cid, {}).get('name', cid))
            for cid in concept_ids
        ]
        if self.evolution is not None and not self.ablation_config.disable_episodic_memory:
            similar_episodes = self.evolution.retrieve_similar_episodes(
                problem_text,
                top_k=3,
                concepts=concept_names,
            )
            for ep in similar_episodes:
                retrieval_score = ep.get('retrieval_score', 0)
                if ep.get('is_worked_example') and retrieval_score > 0.8:
                    strat_name = ep.get('strategy', '')
                    if strat_name:
                        familiar_strategies[strat_name] = self.familiarity_bonus
                        episodic_hints.append({
                            'source_problem': ep.get('problem_text', '')[:80],
                            'strategy': strat_name,
                            'score': retrieval_score,
                            'evaluation_score': ep.get('score', 0),
                            'bonus': self.familiarity_bonus
                        })
                        logger.info(f"  [EPISODIC-MEMORY] Found familiar strategy '{strat_name}' "
                                   f"from similar problem (score={retrieval_score:.2f})")
        
        self._last_episodic_hints = episodic_hints  # 供 Reasoner 读取
        
        strategies = []
        specific_concept_ids = {
            cid for cid in concept_ids
            if not self._is_generic_concept(self.graph.nodes.get(cid, {}).get('name', cid))
        }
        
        for concept_id in concept_ids:
            if specific_concept_ids and concept_id not in specific_concept_ids:
                continue
            concept_name = str(self.graph.nodes.get(concept_id, {}).get('name', concept_id))
            successors = list(self.graph.successors(concept_id))
            
            for succ in successors:
                node_data = self.graph.nodes.get(succ, {})
                if node_data.get('layer') != 'L2':
                    continue
                
                strategy_name = node_data.get('name', '')
                strategy_type = node_data.get('strategy_type', 'positive')
                trigger = node_data.get('trigger', '')
                mastery = node_data.get('mastery', 0.5)

                if strategy_type == 'negative' and self.ablation_config.disable_negative_strategies:
                    continue
                
                if strategy_type == 'negative' and trigger:
                    # === 改进: 使用混合匹配 ===
                    trigger_text = self._choice_free_problem_text(problem_text)
                    lexical_score, lexical_matches = self._trigger_lexical_evidence(trigger_text, trigger)
                    weak_direct_kc = self._has_weak_direct_kc_evidence(concept_name, student_context)
                    if lexical_score <= 0 and not weak_direct_kc:
                        logger.debug(
                            "S- '%s' suppressed: no explicit trigger or weak direct KC evidence",
                            strategy_name,
                        )
                        continue
                    if self.ablation_config.disable_trigger_hybrid_matching:
                        trigger_score = self.matcher.embedding_match(trigger_text, trigger)
                    else:
                        trigger_score = self.matcher.hybrid_match(trigger_text, trigger)
                    if weak_direct_kc:
                        trigger_score = max(trigger_score, 0.35)
                    if lexical_score > 0:
                        trigger_score = max(trigger_score, lexical_score)
                    attractiveness = trigger_score * (1.2 - mastery)
                    logger.debug(
                        "S- '%s' trigger='%s' score=%.3f lexical=%.3f matches=%s weak_direct=%s",
                        strategy_name,
                        trigger,
                        trigger_score,
                        lexical_score,
                        lexical_matches,
                        weak_direct_kc,
                    )
                else:
                    strat_emb = self.embedder.encode_single(strategy_name)
                    sim = float(np.dot(problem_emb, strat_emb))
                    attractiveness = sim * mastery
                
                # === v0.4 附加情景记忆熟悉度权重 ===
                if strategy_name in familiar_strategies:
                    bonus = familiar_strategies[strategy_name]
                    old_attractiveness = attractiveness
                    attractiveness += bonus
                    logger.info(f"  [FAMILIARITY-BONUS] '{strategy_name}': "
                               f"{old_attractiveness:.3f} + {bonus:.3f} = {attractiveness:.3f}")
                
                strategies.append((succ, attractiveness, {
                    'name': strategy_name,
                    'type': strategy_type,
                    'trigger': trigger,
                    'mastery': mastery,
                    'concept_id': concept_id
                }))
        
        return strategies
    
    def _is_generic_concept(self, concept_name: str) -> bool:
        normalized = self._normalize_concept_label(concept_name)
        generic_names = {
            'access control',
            'query',
            'select',
            'dml',
            'relation',
            'tuple',
            'cardinality',
            'equality',
        }
        return normalized in generic_names

    def plan_multi_strategy(self, problem_text: str, concept_ids: List[str],
                            working_memory: 'WorkingMemory' = None) -> List[str]:
        """
        v0.4 子目标路由 (Sub-goal Routing)
        
        分析问题是否需要跨概念组合多个 L2 战略，
        输出一个战略ID序列 [strategy_id_1, strategy_id_2, ...]
        
        判断依据:
        - 如果匹配到的 top 概念 > 1 且覆盖不同知识域，启用多战略路由
        - 每个概念选择其最优正向战略组成序列
        
        Args:
            problem_text: 题目文本
            concept_ids: 匹配到的概念ID列表
            working_memory: 当前工作记忆（用于二次规划）
        
        Returns:
            有序的战略ID列表
        """
        routed_concept_ids = [
            cid for cid in concept_ids
            if not self._is_generic_concept(self.graph.nodes.get(cid, {}).get('name', cid))
        ]

        if len(routed_concept_ids) <= 1:
            return []  # 单概念题无需多战略路由
        
        # 检测概念是否跨知识域
        concept_domains = set()
        for cid in routed_concept_ids:
            data = self.graph.nodes.get(cid, {})
            domain = data.get('domain', data.get('name', cid))
            concept_domains.add(domain)
        
        if len(concept_domains) <= 1:
            return []  # 同域概念，标准单战略即可
        
        # 为每个概念选择最优正向战略
        strategy_sequence = []
        for concept_id in routed_concept_ids:
            best_strat = None
            best_score = -1
            
            for succ in self.graph.successors(concept_id):
                node_data = self.graph.nodes.get(succ, {})
                if node_data.get('layer') != 'L2':
                    continue
                if node_data.get('strategy_type', 'positive') != 'positive':
                    continue  # 组合路径只用正向战略
                
                strat_emb = self.embedder.encode_single(node_data.get('name', ''))
                problem_emb = self.embedder.encode_single(problem_text)
                sim = float(np.dot(problem_emb, strat_emb))
                score = sim * node_data.get('mastery', 0.5)
                
                if score > best_score:
                    best_score = score
                    best_strat = (succ, node_data)
            
            if best_strat:
                strategy_sequence.append(best_strat)
        
        # 至少需要2个不同战略才启用组合
        unique_strats = set(s[0] for s in strategy_sequence)
        if len(unique_strats) < 2:
            return []
        
        logger.info(f"  [SUB-GOAL-ROUTING] Multi-strategy sequence: "
                   f"{[s[1].get('name') for s in strategy_sequence]}")
        
        return strategy_sequence
    
    def decide(
        self,
        strategies: List[Tuple[str, float, dict]],
        temperature: float = 0.5,
        sample: bool = False,
    ) -> Tuple[str, dict]:
        """决策阶段: 默认选择最大后验战略，可选 Softmax 采样。"""
        if not strategies:
            logger.warning("No strategies available for decision!")
            return None, {}
        
        if sample and random.random() < self.exploration_rate:
            chosen = random.choice(strategies)
            logger.info(f"[Exploration] Randomly selected: {chosen[2].get('name')}")
            return chosen[0], chosen[2]
        
        attractions = np.array([s[1] for s in strategies])
        attractions = np.clip(attractions, -10, 10)
        exp_scores = np.exp(attractions / temperature)
        probs = exp_scores / (exp_scores.sum() + 1e-10)
        
        if sample:
            idx = np.random.choice(len(strategies), p=probs)
        else:
            idx = int(np.argmax(attractions))
        chosen = strategies[idx]
        
        logger.info(f"[Decision] Selected strategy: {chosen[2].get('name')} "
                   f"(type={chosen[2].get('type')}, prob={probs[idx]:.3f})")
        
        return chosen[0], chosen[2]
