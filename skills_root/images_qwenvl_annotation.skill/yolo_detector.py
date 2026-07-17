from ultralytics import YOLO


class YOLODetector:


    def __init__(self, model_path):

        self.model=YOLO(
            model_path
        )



    def detect(self,image):

        result=self.model(
            image,
            verbose=False
        )[0]


        objects=[]


        for box in result.boxes:

            cls=int(
                box.cls[0]
            )


            conf=float(
                box.conf[0]
            )


            xyxy=box.xyxy[0].tolist()


            objects.append({

                "cls":cls,

                "conf":conf,

                "bbox":xyxy
            })


        return objects