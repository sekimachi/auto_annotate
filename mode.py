import cv2
from ultralytics import YOLO

# ============================================================
# 設定
# ============================================================

MODEL_PATH = "best (11).pt"   # 使用するYOLOモデル
CAMERA_ID = 0            # カメラ番号
CONF_THRES = 0.1         # 信頼度しきい値

# ============================================================
# YOLOモデル読み込み
# ============================================================

print("YOLOモデルを読み込んでいます...")

model = YOLO(MODEL_PATH)

print("モデル読み込み完了")
print("クラス一覧:")
print(model.names)

# ============================================================
# カメラ開始
# ============================================================

cap = cv2.VideoCapture(CAMERA_ID, cv2.CAP_DSHOW)

if not cap.isOpened():
    print("カメラを開けませんでした")
    exit()

# 解像度
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

# ============================================================
# リアルタイム処理
# ============================================================

while True:

    ret, frame = cap.read()

    if not ret:
        print("映像を取得できませんでした")
        break

    # --------------------------------------------------------
    # YOLO推論
    # --------------------------------------------------------

    results = model(
        frame,
        conf=CONF_THRES,
        verbose=False
    )

    # --------------------------------------------------------
    # BBOX描画
    # --------------------------------------------------------

    for result in results:

        boxes = result.boxes

        for box in boxes:

            # BBOX座標
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)

            # 信頼度
            confidence = float(box.conf[0])

            # クラス番号
            class_id = int(box.cls[0])

            # クラス名
            class_name = model.names[class_id]

            # BBOX
            cv2.rectangle(
                frame,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                2
            )

            # 表示文字
            label = f"{class_name} {confidence:.2f}"

            # 文字背景
            (text_w, text_h), baseline = cv2.getTextSize(
                label,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                2
            )

            cv2.rectangle(
                frame,
                (x1, y1 - text_h - baseline - 5),
                (x1 + text_w, y1),
                (0, 255, 0),
                -1
            )

            # クラス名・信頼度
            cv2.putText(
                frame,
                label,
                (x1, y1 - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 0),
                2
            )

    # --------------------------------------------------------
    # FPS表示
    # --------------------------------------------------------

    fps = cap.get(cv2.CAP_PROP_FPS)

    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    # --------------------------------------------------------
    # ウィンドウ表示
    # --------------------------------------------------------

    cv2.imshow("YOLO Real-Time Detection", frame)

    # ESCで終了
    key = cv2.waitKey(1) & 0xFF

    if key == 27:
        break

# ============================================================
# 終了処理
# ============================================================

cap.release()
cv2.destroyAllWindows()

print("終了しました")