from agent_core.skill_loader import SkillLoader
from agent_core.skill_agent import SkillAgent
from agent_core.skill_executor import SkillExecutor

if __name__ == "__main__":
    # 1.加载全部技能元数据（发现阶段初始化）
    loader = SkillLoader(skill_root="./skills_root")
    # 查看是否加载成功
    print(loader.get_candidate_prompt())
    # 2.初始化Agent
    agent = SkillAgent(
        skill_loader=loader,
        llm_api_url="https://api.deepseek.com/chat/completions",
        api_key="sk-c275befa66cf449f872f8bc02bc719ae"
    )
    # 用户自然语言指令（对应工单演示视频需求）
    user_cmd = "读取视频video/test.mp4，抽帧后调用Qwen3VL自动标注，训练优化YOLO26模型"
    # 全局入参
    params = {

        "video_path":
        "./video/test.mp4",

        "frame_interval":
        10,


        "images":
        "./output/images",


        "yolo":
        "./yolo26n.pt",


        "qwen":
        "./models/Qwen--Qwen3-VL-2B-Instruct/snapshots/master",


        "output":
        "./output/qwen_compare",


        "data":
        "./dataset/data.yaml",


        "model":
        "./yolo26n.pt",


        "epochs":
        40,


        "imgsz":
        640,


        "batch":
        8

    }
    # 完整闭环执行
    pipeline_result = SkillExecutor.run_pipeline(agent, user_cmd, params)
    print("闭环流程全部执行完毕，输出模型权重")

