# import os
# import re
# from dataclasses import dataclass# 

# @dataclass
# class SkillMeta:
#     name: str
#     desc: str
#     full_path: str
#     md_content: str# 

# class SkillLoader:
#     def __init__(self, skill_root: str):
#         self.skill_root = skill_root
#         self.all_skills: list[SkillMeta] = []
#         self.load_all_meta()# 

#     def load_single_skill(self, skill_dir: str) -> SkillMeta | None:
#         md_path = os.path.join(skill_dir, "SKILL.md")
#         if not os.path.exists(md_path):
#             return None
#         with open(md_path, "r", encoding="utf-8") as f:
#             md_text = f.read()
#         # 正则提取metadata片段
#         meta_block = re.search(r"<metadata>(.*?)</metadata>", md_text, re.S)
#         if not meta_block:
#             return None
#         meta_text = meta_block.group(1)
#         name = re.search(r"name:\s*(.+)", meta_text).group(1).strip()
#         desc = re.search(r"description:\s*(.+)", meta_text).group(1).strip()
#         return SkillMeta(name=name, desc=desc, full_path=skill_dir, md_content=md_text)# 

#     def load_all_meta(self):
#         # 遍历所有 .skill 文件夹
#         for entry in os.listdir(self.skill_root):
#             full_p = os.path.join(self.skill_root, entry)
#             if os.path.isdir(full_p) and entry.endswith(".skill"):
#                 skill_meta = self.load_single_skill(full_p)
#                 if skill_meta:
#                     self.all_skills.append(skill_meta)# 

#     def get_candidate_prompt(self) -> str:
#         """构造给LLM的技能列表Prompt，用于匹配"""
#         buf = []
#         for idx, sk in enumerate(self.all_skills):
#             buf.append(f"工具{idx+1}：name={sk.name}，description={sk.desc}")
#         return "\n".join(buf)



import os
import re
from dataclasses import dataclass


@dataclass
class SkillMeta:
    name: str
    desc: str
    full_path: str
    md_content: str



class SkillLoader:

    def __init__(self, skill_root: str):

        self.skill_root = skill_root

        self.all_skills: list[SkillMeta] = []

        self.load_all_meta()



    def load_single_skill(self, skill_dir: str) -> SkillMeta | None:

        md_path = os.path.join(
            skill_dir,
            "SKILL.md"
        )


        if not os.path.exists(md_path):
            return None


        with open(
            md_path,
            "r",
            encoding="utf-8"
        ) as f:

            md_text = f.read()



        meta_block = re.search(
            r"<metadata>(.*?)</metadata>",
            md_text,
            re.S
        )


        if not meta_block:
            return None



        meta_text = meta_block.group(1)



        name_match = re.search(
            r"name:\s*(.+)",
            meta_text
        )

        desc_match = re.search(
            r"description:\s*(.+)",
            meta_text
        )


        if not name_match or not desc_match:
            return None



        name = name_match.group(1).strip()

        desc = desc_match.group(1).strip()



        return SkillMeta(

            name=name,

            desc=desc,

            full_path=skill_dir,

            md_content=md_text

        )




    def load_all_meta(self):

        """
        按照Pipeline流程加载Skill

        video_extract
              ↓
        images_qwenvl_annotation
              ↓
        yolo_dataset_generation

        """



        # 固定执行流程

        skill_order = [

            "video_frame_extraction.skill",

            "images_qwenvl_annotation.skill",

            "yolo_dataset_generation.skill"

        ]



        for skill_name in skill_order:


            full_path = os.path.join(

                self.skill_root,

                skill_name

            )


            if os.path.isdir(full_path):


                skill_meta = self.load_single_skill(

                    full_path

                )


                if skill_meta:


                    self.all_skills.append(

                        skill_meta

                    )



        # 防止以后新增skill没有加入排序

        for entry in os.listdir(self.skill_root):


            if entry in skill_order:

                continue



            full_p = os.path.join(

                self.skill_root,

                entry

            )


            if os.path.isdir(full_p) and entry.endswith(".skill"):


                skill_meta = self.load_single_skill(

                    full_p

                )


                if skill_meta:


                    self.all_skills.append(

                        skill_meta

                    )





    def get_candidate_prompt(self) -> str:


        """
        构造给LLM看的技能列表
        """


        buf = []


        for idx, sk in enumerate(self.all_skills):


            buf.append(

                f"工具{idx+1}：name={sk.name}，description={sk.desc}"

            )


        return "\n".join(buf)