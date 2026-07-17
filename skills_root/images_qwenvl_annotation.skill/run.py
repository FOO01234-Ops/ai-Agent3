import os
import sys
import json
import ast
from tqdm import tqdm

from yolo_detector import YOLODetector
from qwen3vl import Qwen3VLDetector



def parse_args():

    raw = sys.argv[1]


    try:
        return json.loads(raw)

    except:
        return ast.literal_eval(raw)



class QwenYOLOPipeline:


    def __init__(
            self,
            yolo_path,
            qwen_path
    ):

        print("Loading YOLO...")

        self.yolo = YOLODetector(
            yolo_path
        )


        print("Loading Qwen3VL...")

        self.qwen = Qwen3VLDetector(
            qwen_path
        )



    def run(
            self,
            image_dir,
            output_dir
    ):


        os.makedirs(
            output_dir,
            exist_ok=True
        )


        results={}


        images=[
            x for x in os.listdir(image_dir)
            if x.endswith(".jpg")
        ]


        for img_name in tqdm(images):


            print(
                "Processing:",
                img_name
            )


            img_path=os.path.join(
                image_dir,
                img_name
            )


            # YOLO
            yolo_objects=self.yolo.detect(
                img_path
            )


            # Qwen
            qwen_objects=self.qwen.detect(
                img_path
            )


            results[img_name]={

                "yolo_objects":
                yolo_objects,

                "qwen_objects":
                qwen_objects
            }



        save=os.path.join(
            output_dir,
            "compare.json"
        )


        with open(
            save,
            "w",
            encoding="utf-8"
        ) as f:

            json.dump(
                results,
                f,
                ensure_ascii=False,
                indent=2
            )


        print(
            "Saved:",
            save
        )




def main():

    args=parse_args()


    pipeline=QwenYOLOPipeline(

        yolo_path=args["yolo"],

        qwen_path=args["qwen"]

    )


    pipeline.run(

        image_dir=args["images"],

        output_dir=args["output"]

    )



if __name__=="__main__":

    main()