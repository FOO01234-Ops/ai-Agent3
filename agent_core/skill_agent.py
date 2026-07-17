import requests
import json


from agent_core.skill_loader import SkillLoader, SkillMeta


class SkillAgent:
    def __init__(self, skill_loader: SkillLoader, llm_api_url: str, api_key: str):
        self.loader = skill_loader
        self.llm_url = llm_api_url
        self.key = api_key

    def match_skills(self, user_query: str) -> list[str]:
        """阶段1：发现 - LLM匹配所需技能name列表"""
        skill_list_text = self.loader.get_candidate_prompt()
        prompt = f"""
你是技能匹配助手，根据用户需求选出需要调用的工具name，仅输出json数组，无多余文字。
可用工具列表：
{skill_list_text}
用户需求：{user_query}
输出格式示例：["skill_a", "skill_b"]
"""
        payload = {
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.0
        }
        headers = {"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"}
        resp = requests.post(self.llm_url, json=payload, headers=headers)
        res_json = resp.json()
        output_text = res_json["choices"][0]["message"]["content"].strip()
        matched_names = json.loads(output_text)
        return matched_names

    def get_skill_by_name(self, name: str) -> SkillMeta:
        """根据name获取完整Skill，阶段2：激活，读取完整md上下文"""
        for sk in self.loader.all_skills:
            if sk.name == name:
                return sk
        raise ValueError(f"未找到技能：{name}")