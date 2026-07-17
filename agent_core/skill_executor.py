import os
import json
import subprocess
import sys


from agent_core.skill_loader import SkillMeta
from agent_core.skill_agent import SkillAgent

class SkillExecutor:
    @staticmethod
    def run_skill(skill_meta: SkillMeta, args: dict):
        """执行指定skill的run.py，传入业务参数"""
        run_script = os.path.join(skill_meta.full_path, "run.py")
        if not os.path.exists(run_script):
            raise FileNotFoundError(f"技能{skill_meta.name}缺少run.py")
        # 将参数字典序列化传入脚本
        arg_str = json.dumps(args)
        proc = subprocess.Popen(
            [sys.executable, run_script, arg_str],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        stdout, stderr = proc.communicate()
        return {
            "skill": skill_meta.name,
            "code": proc.returncode,
            "stdout": stdout,
            "stderr": stderr
        }

    @staticmethod
    def run_pipeline(agent: SkillAgent, user_query: str, global_args: dict):
        """完整流水线：匹配 → 逐个激活执行"""
        # 1.发现阶段：匹配技能
        matched_names = agent.match_skills(user_query)
        print(f"【发现阶段】匹配技能：{matched_names}")
        results = []
        for sk_name in matched_names:
            # 2.激活阶段：加载完整skill上下文
            sk_meta = agent.get_skill_by_name(sk_name)
            print(f"【激活阶段】加载{sk_name}完整指令上下文")
            # 3.执行阶段：调用脚本
            exec_res = SkillExecutor.run_skill(sk_meta, global_args)
            results.append(exec_res)
            if exec_res["code"] != 0:
                print(f"技能{sk_name}执行失败：{exec_res['stderr']}")
                break
        return results