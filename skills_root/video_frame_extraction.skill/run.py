import os
import cv2
import sys
import json
import ast


def parse_args():
    """
    支持:
    1. json:
    {"video_path":"video/test.mp4"}

    2. python dict:
    {'video_path':'video/test.mp4'}
    """

    if len(sys.argv) < 2:
        raise RuntimeError(
            "缺少参数\n"
            "示例:\n"
            "python run.py \"{'video_path':'video/test.mp4','frame_interval':10,'output_dir':'./output/images'}\""
        )

    raw = sys.argv[1]


    try:
        # Agent传入
        args = json.loads(raw)

    except Exception:
        # PowerShell测试
        args = ast.literal_eval(raw)


    return args



def extract_frames(
        video_path,
        frame_interval=10,
        output_dir="./output/images"
):

    if not os.path.exists(video_path):
        raise FileNotFoundError(
            f"视频不存在: {video_path}"
        )


    os.makedirs(
        output_dir,
        exist_ok=True
    )


    cap = cv2.VideoCapture(video_path)


    if not cap.isOpened():
        raise RuntimeError(
            "视频打开失败"
        )


    frame_id = 0
    save_id = 0


    while True:

        ret, frame = cap.read()

        if not ret:
            break


        # 每隔N帧保存
        if frame_id % frame_interval == 0:

            save_path = os.path.join(
                output_dir,
                f"frame_{save_id:06d}.jpg"
            )


            cv2.imwrite(
                save_path,
                frame
            )

            save_id += 1


        frame_id += 1


    cap.release()


    return {
        "frames": save_id,
        "output": output_dir
    }



def main():

    args = parse_args()


    result = extract_frames(
        video_path=args.get(
            "video_path"
        ),

        frame_interval=args.get(
            "frame_interval",
            10
        ),

        output_dir=args.get(
            "output_dir",
            "./output/images"
        )
    )


    print(result)



if __name__ == "__main__":

    main()


