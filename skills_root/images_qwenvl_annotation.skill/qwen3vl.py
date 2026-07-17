import torch

from PIL import Image

from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText
)



class Qwen3VLDetector:


    def __init__(
            self,
            model_path
    ):


        print("Loading Qwen3VL...")


        self.device="cuda" if torch.cuda.is_available() else "cpu"



        self.processor=AutoProcessor.from_pretrained(
            model_path
        )


        self.model=AutoModelForImageTextToText.from_pretrained(

            model_path,

            torch_dtype=torch.float16,

            device_map="auto"

        )


        self.model.eval()


        print("Qwen3VL Ready")



    def detect(
            self,
            image_path
    ):


        image=Image.open(
            image_path
        ).convert("RGB")


        # 降低视觉输入尺寸
        image.thumbnail(
            (768,768)
        )



        prompt="""

请检测图片中的目标。

只输出JSON数组:

[
{
"class":"person",
"bbox":[x1,y1,x2,y2]
}
]

不要输出解释。

"""



        messages=[

            {

                "role":"user",

                "content":[

                    {
                        "type":"image",
                        "image":image
                    },

                    {
                        "type":"text",
                        "text":prompt
                    }

                ]

            }

        ]



        inputs=self.processor.apply_chat_template(

            messages,

            add_generation_prompt=True,

            tokenize=True,

            return_tensors="pt",

            return_dict=True

        )


        inputs={
            k:v.to(self.model.device)
            for k,v in inputs.items()
        }



        with torch.no_grad():

            output=self.model.generate(

                **inputs,

                max_new_tokens=128,

                do_sample=False

            )



        text=self.processor.decode(

            output[0],

            skip_special_tokens=True

        )



        return self.parse_json(text)



    def parse_json(self,text):

        import json
        import re


        try:

            match=re.search(
                r"\[.*\]",
                text,
                re.S
            )


            if match:

                return json.loads(
                    match.group()
                )


        except:

            pass


        return []