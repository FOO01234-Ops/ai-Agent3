import os
import sys
import json
import subprocess



class YOLO26Trainer:


    def __init__(
            self,
            data_yaml,
            model="yolo26n.pt"
    ):

        self.data_yaml=data_yaml
        self.model=model



    def train(
            self,
            epochs=40,
            imgsz=640,
            batch=8
    ):


        cmd=[

            "yolo",

            "detect",

            "train",

            f"model={self.model}",

            f"data={self.data_yaml}",

            f"epochs={epochs}",

            f"imgsz={imgsz}",

            f"batch={batch}"

        ]



        print(
            "Running:",
            " ".join(cmd)
        )


        process=subprocess.run(
            cmd,
            text=True
        )


        return process.returncode





def main():


    params=json.loads(
        sys.argv[1]
        .replace("'",'"')
    )


    trainer=YOLO26Trainer(

        data_yaml=params["data"],

        model=params.get(
            "model",
            "yolo26n.pt"
        )

    )


    code=trainer.train(

        epochs=params.get(
            "epochs",
            40
        ),

        imgsz=params.get(
            "imgsz",
            640
        ),

        batch=params.get(
            "batch",
            8
        )

    )


    print(
        {
            "train_code":code,
            "result":
            "success" if code==0 else "failed"
        }
    )



if __name__=="__main__":

    main()