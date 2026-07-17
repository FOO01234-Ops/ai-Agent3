import os
import json
import shutil
import random



# 输入
COMPARE_JSON = "./output/qwen_compare/compare.json"

IMAGE_DIR = "./output/images"


# 输出
DATASET_DIR = "./dataset"



CLASSES = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "bus",
    "truck",
    "traffic light"
]



def convert_bbox(
        bbox,
        img_w,
        img_h
):

    x1,y1,x2,y2=bbox


    cx=(x1+x2)/2/img_w
    cy=(y1+y2)/2/img_h

    w=(x2-x1)/img_w
    h=(y2-y1)/img_h


    return cx,cy,w,h




def main():


    # 创建目录

    for p in [

        "images/train",
        "images/val",
        "labels/train",
        "labels/val"

    ]:

        os.makedirs(
            os.path.join(
                DATASET_DIR,p
            ),
            exist_ok=True
        )



    with open(
        COMPARE_JSON,
        "r",
        encoding="utf-8"
    ) as f:

        data=json.load(f)



    images=list(data.keys())


    random.shuffle(images)



    split=int(
        len(images)*0.8
    )


    train_images=images[:split]

    val_images=images[split:]



    for mode,items in [

        ("train",train_images),

        ("val",val_images)

    ]:


        for img_name in items:


            src=os.path.join(
                IMAGE_DIR,
                img_name
            )


            dst=os.path.join(

                DATASET_DIR,

                "images",

                mode,

                img_name

            )


            shutil.copy(
                src,
                dst
            )



            labels=[]


            objects=data[img_name]["qwen_objects"]



            for obj in objects:


                cls=obj["cls"]


                bbox=obj["bbox"]



                # 读取图片尺寸

                from PIL import Image

                img=Image.open(src)

                w,h=img.size



                cx,cy,bw,bh=convert_bbox(

                    bbox,

                    w,

                    h

                )


                labels.append(

                    f"{cls} {cx} {cy} {bw} {bh}"

                )



            txt=img_name.replace(
                ".jpg",
                ".txt"
            )


            label_path=os.path.join(

                DATASET_DIR,

                "labels",

                mode,

                txt

            )


            with open(
                label_path,
                "w"
            ) as f:

                f.write(
                    "\n".join(labels)
                )



    create_yaml()



    print(
        "YOLO dataset generated"
    )




def create_yaml():


    yaml=f"""
path: ./dataset

train: images/train

val: images/val


names:

  0: person

  1: bicycle

  2: car

  3: motorcycle

  4: bus

  5: truck

  6: traffic light
"""


    with open(
        "./dataset/data.yaml",
        "w"
    ) as f:

        f.write(yaml)



if __name__=="__main__":

    main()