import json
import re
import os
import logging
import numpy as np
from sentence_transformers import SentenceTransformer
from secsa.core.llm_backends import LLMBackendConfig, OpenAICompatibleLLM
from secsa.legacy.kg_config import KG_CONFIG

logger = logging.getLogger("SECSA_KG_Modules")


class EmbeddingModelUnavailable(RuntimeError):
    """Raised when the configured embedding model is not available locally."""

class KGDataProvider:
    @staticmethod
    def load_clean_data(filepath: str, limit: int = None):
        with open(filepath, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        problems = []
        for user_log in raw_data:
            for log in user_log.get("logs", []):
                clean_text = re.sub(r'<[^>]+>', '', log.get("exer_content", "")).strip()
                clean_sol = re.sub(r'<[^>]+>', '', log.get("exer_analysis", "")).strip()
                
                score = log.get("score", 0)
                student_wrong_record = None
                if score == 0:
                    student_wrong_record = "Student Answered Incorrectly" 

                problems.append({
                    "id": f"q_{log['exer_id']}",
                    "text": clean_text,
                    "solution": clean_sol,
                    "score": score,
                    "wrong_record": student_wrong_record,
                    "raw_data": log
                })
        unique_probs = {p['id']: p for p in problems}.values()
        final_list = list(unique_probs)
        if limit: return final_list[:limit]
        return final_list

class KGEmbedder:
    def __init__(self, model_name: str = None, cache_dir: str = None):
        self.model_name = model_name or KG_CONFIG["embedding_model"]
        self.cache_dir = cache_dir or KG_CONFIG["cache_dir"]
        os.makedirs(self.cache_dir, exist_ok=True)
        try:
            self.model = SentenceTransformer(self.model_name, cache_folder=self.cache_dir)
        except Exception:
            raise EmbeddingModelUnavailable(
                "Embedding model is not available in the configured cache. "
                f"model={self.model_name!r}, cache_dir={self.cache_dir!r}. "
                "Set SECSA_CACHE_DIR to a populated cache, use a local model path "
                "via SECSA_EMBEDDING_MODEL, or rerun the experiment with "
                "--allow-model-download during machine setup."
            ) from None

    def encode(self, texts):
        embeddings = self.model.encode(texts, show_progress_bar=True)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings / np.maximum(norms, 1e-10)

    def encode_single(self, text):
        return self.encode([text])[0]

class KGReasoningEngine:
    def __init__(
        self,
        *,
        provider: str = None,
        model: str = None,
        base_url: str = None,
        api_key: str = None,
        api_key_envs=None,
        temperature=None,
        reasoning_effort: str = None,
        thinking: str = None,
        timeout_seconds=None,
        max_retries=None,
        llm_config: LLMBackendConfig = None,
    ):
        self.llm_config = llm_config or LLMBackendConfig.from_env(
            provider=provider or KG_CONFIG.get("llm_provider", "deepseek"),
            model=model or KG_CONFIG.get("llm_model", "deepseek-chat"),
            base_url=base_url or KG_CONFIG.get("base_url", "https://api.deepseek.com"),
            api_key=api_key or KG_CONFIG.get("llm_api_key") or KG_CONFIG.get("deepseek_api_key", ""),
            api_key_envs=api_key_envs,
            temperature=temperature if temperature is not None else KG_CONFIG.get("llm_temperature", 0.3),
            reasoning_effort=reasoning_effort or KG_CONFIG.get("llm_reasoning_effort", ""),
            thinking=thinking or KG_CONFIG.get("llm_thinking", ""),
            timeout_seconds=timeout_seconds if timeout_seconds is not None else KG_CONFIG.get("llm_timeout_seconds", None),
            max_retries=max_retries if max_retries is not None else KG_CONFIG.get("llm_max_retries", None),
        )
        self.backend = OpenAICompatibleLLM(self.llm_config)
        self.api_key = self.llm_config.api_key
        self.base_url = self.llm_config.base_url
        self.model = self.llm_config.model
        self.provider = self.llm_config.provider
        self.client = self.backend.client
        if not self.api_key:
            logger.warning(
                "No LLM API key configured. Set SECSA_LLM_API_KEY, "
                "SECSA_DEEPSEEK_API_KEY, or DEEPSEEK_API_KEY to enable LLM calls."
            )

    def _clean_json(self, text: str) -> str:
        text = re.sub(r'```json\s*', '', text)
        text = re.sub(r'```\s*', '', text)
        return text.strip()

    def _call(self, prompt: str) -> str:
        return self.backend._call(prompt)

    def metadata(self) -> dict:
        return self.backend.metadata()

    def generate_concept_name(self, texts) -> tuple:
        prompt = f"""
        Role: Physics Expert.
        Samples: {texts[:2]}
        Task: Identify the core concept.
        Output JSON: {{"name": "Concept", "definition": "Def"}}
        """
        try:
            res = self._clean_json(self._call(prompt))
            data = json.loads(res)
            return data.get("name", "Unknown"), data.get("definition", "")
        except:
            return "General Concept", ""

    # === [NEW] 生成误解战略 (S-) ===
    def generate_misconception_strategy(self, concept_name, wrong_problem_texts=None) -> dict:
        """
        基于概念生成常见的误解思路 (Negative Strategy)
        """
        context = ""
        if wrong_problem_texts:
            context = f"Context: Students failed these problems: {wrong_problem_texts[:1]}"
            
        prompt = f"""
        Role: Pedagogical Expert.
        Concept: {concept_name}
        {context}
        Task: Identify ONE common "Misconception Strategy" (S-) or flawed approach students use for this concept.
        Example: For "Conservation of Energy", S- might be "Ignoring Work done by Friction".
        
        Output JSON: 
        {{
            "name": "Name of the Flawed Strategy",
            "trigger": "Keywords that tempt students to use this (e.g., 'smooth')",
            "description": "Brief explanation of the flaw"
        }}
        """
        try:
            res = self._clean_json(self._call(prompt))
            return json.loads(res)
        except:
            return None

    def explode_strategy_steps(self, strategy_name) -> list:
        prompt = f"""
        Task: Decompose strategy "{strategy_name}" into 3-5 atomic steps.
        Output JSON Array: ["Step 1", "Step 2"...]
        """
        try:
            res = self._clean_json(self._call(prompt))
            data = json.loads(res)
            return data if isinstance(data, list) else ["Analyze", "Solve"]
        except:
            return ["Step 1", "Step 2"]

    def diagnose_failure_point(self, problem_text, correct_steps) -> dict:
        # 如果是 steps 列表，转换成字符串
        if isinstance(correct_steps, list):
            steps_str = "\n".join([f"{i+1}. {s}" for i, s in enumerate(correct_steps)])
        else:
            steps_str = str(correct_steps)
            
        prompt = f"""
        Problem: {problem_text[:400]}...
        The student got this WRONG (Score: 0).
        Steps executed:
        {steps_str}

        Task: Infer the most likely step where the student failed.
        Output JSON: 
        {{
            "failed_step_index": 1, 
            "misconception": "Brief description of the error at this step"
        }}
        """
        try:
            res = self._clean_json(self._call(prompt))
            return json.loads(res)
        except:
            return None

    # === [NEW] 生成步骤级陷阱 (用于主动注入) ===
    def hallucinate_common_error(self, correct_step_text) -> dict:
        prompt = f"""
        Role: Cognitive Scientist.
        Task: Identify a common "slip" or atomic error for the skill: "{correct_step_text}".
        Constraints: Return a specific, atomic error logic.
        Output JSON: {{"misconception": "Description of the error"}}
        """
        try:
            res = self._clean_json(self._call(prompt))
            return json.loads(res)
        except:
            return None
