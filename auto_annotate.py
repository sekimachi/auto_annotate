
import os
import glob
import random
import shutil
import tkinter as tk
from tkinter import filedialog, messagebox

from ultralytics import YOLO
import cv2


# ============================================================
# 設定
# ============================================================

IMAGE_DIR = "images"
LABEL_DIR = "labels"

CONF_THRES = 0.3

WINDOW_NAME = "Manual Annotation"

VAL_RATIO = 0.2

RANDOM_SEED = 42


# ============================================================
# クラス設定GUI
# ============================================================

def select_classes():

    result = []

    root = tk.Tk()

    root.title("クラス設定")
    root.geometry("650x550")
    root.resizable(False, False)

    tk.Label(
        root,
        text="アノテーションするクラスを設定",
        font=("Arial", 18, "bold")
    ).pack(pady=15)

    tk.Label(
        root,
        text="クラス数とクラス名を設定してください",
        font=("Arial", 10)
    ).pack(pady=5)

    count_frame = tk.Frame(root)
    count_frame.pack(pady=10)

    tk.Label(
        count_frame,
        text="クラス数：",
        font=("Arial", 11)
    ).pack(side="left")

    class_count_var = tk.IntVar(value=1)

    tk.Spinbox(
        count_frame,
        from_=1,
        to=9,
        textvariable=class_count_var,
        width=10,
        font=("Arial", 11)
    ).pack(
        side="left",
        padx=10
    )

    class_frame = tk.LabelFrame(
        root,
        text=" クラス名 ",
        padx=15,
        pady=15
    )

    class_frame.pack(
        fill="both",
        expand=True,
        padx=20,
        pady=10
    )

    class_entries = []

    def generate_entries():

        for widget in class_frame.winfo_children():
            widget.destroy()

        class_entries.clear()

        try:
            count = int(class_count_var.get())

        except Exception:

            messagebox.showerror(
                "エラー",
                "クラス数が正しくありません。",
                parent=root
            )

            return

        for i in range(count):

            frame = tk.Frame(class_frame)
            frame.pack(
                fill="x",
                pady=5
            )

            tk.Label(
                frame,
                text=f"クラス {i}:",
                width=12,
                anchor="w"
            ).pack(side="left")

            entry = tk.Entry(
                frame,
                width=40
            )

            entry.pack(
                side="left",
                padx=10
            )

            class_entries.append(entry)

    tk.Button(
        count_frame,
        text="クラス入力欄を作成",
        command=generate_entries
    ).pack(side="left")

    generate_entries()

    def confirm():

        names = []

        for i, entry in enumerate(class_entries):

            name = entry.get().strip()

            if not name:

                messagebox.showwarning(
                    "警告",
                    f"クラス {i} の名前を入力してください。",
                    parent=root
                )

                return

            names.append(name)

        if len(names) != len(set(names)):

            messagebox.showwarning(
                "警告",
                "同じクラス名が存在します。",
                parent=root
            )

            return

        result.extend(names)

        root.destroy()

    tk.Button(
        root,
        text="クラス設定を決定",
        width=30,
        height=2,
        font=("Arial", 12, "bold"),
        command=confirm
    ).pack(pady=15)

    root.mainloop()

    return result


# ============================================================
# モデル選択GUI
#
# クラスごとに複数モデルを割り当てる
# ============================================================

def select_models_for_classes(class_names):

    # --------------------------------------------------------
    # 結果
    #
    # {
    #     0: ["model1.pt", "model2.pt"],
    #     1: ["model3.pt"],
    # }
    # --------------------------------------------------------

    model_assignments = {
        i: []
        for i in range(len(class_names))
    }

    # 実際に読み込むモデルのパス
    all_model_paths = []

    root = tk.Tk()

    root.title("クラス別YOLOモデル設定")
    root.geometry("900x650")
    root.resizable(False, False)

    # ========================================================
    # タイトル
    # ========================================================

    tk.Label(
        root,
        text="クラスごとに参照するYOLOモデルを設定",
        font=("Arial", 18, "bold")
    ).pack(pady=15)

    tk.Label(
        root,
        text="左側でクラスを選択 →「モデルを追加」→ 複数モデルを割り当てできます",
        font=("Arial", 10)
    ).pack(pady=5)

    # ========================================================
    # メインフレーム
    # ========================================================

    main_frame = tk.Frame(root)
    main_frame.pack(
        fill="both",
        expand=True,
        padx=20,
        pady=10
    )

    # ========================================================
    # 左：クラス一覧
    # ========================================================

    left_frame = tk.LabelFrame(
        main_frame,
        text=" クラス ",
        padx=10,
        pady=10
    )

    left_frame.pack(
        side="left",
        fill="y"
    )

    class_listbox = tk.Listbox(
        left_frame,
        width=25,
        height=22,
        font=("Arial", 11),
        exportselection=False
    )

    class_listbox.pack()

    for i, name in enumerate(class_names):

        class_listbox.insert(
            tk.END,
            f"{i + 1}: class {i} - {name}"
        )

    # ========================================================
    # 右：モデル
    # ========================================================

    right_frame = tk.LabelFrame(
        main_frame,
        text=" 選択中クラスのモデル ",
        padx=10,
        pady=10
    )

    right_frame.pack(
        side="left",
        fill="both",
        expand=True,
        padx=(15, 0)
    )

    selected_class_label = tk.Label(
        right_frame,
        text="クラスを選択してください",
        font=("Arial", 13, "bold")
    )

    selected_class_label.pack(
        pady=5
    )

    model_listbox = tk.Listbox(
        right_frame,
        width=65,
        height=18,
        selectmode=tk.EXTENDED,
        font=("Arial", 10),
        exportselection=False
    )

    model_listbox.pack(
        padx=10,
        pady=10
    )

    # ========================================================
    # 現在選択中クラス
    # ========================================================

    current_class_index = [None]

    def update_model_list():

        model_listbox.delete(
            0,
            tk.END
        )

        class_index = current_class_index[0]

        if class_index is None:

            selected_class_label.config(
                text="クラスを選択してください"
            )

            return

        selected_class_label.config(
            text=(
                f"クラス {class_index}: "
                f"{class_names[class_index]}"
            )
        )

        paths = model_assignments[class_index]

        for path in paths:

            model_listbox.insert(
                tk.END,
                path
            )

    def on_class_select(event=None):

        selection = class_listbox.curselection()

        if not selection:
            return

        current_class_index[0] = selection[0]

        update_model_list()

    class_listbox.bind(
        "<<ListboxSelect>>",
        on_class_select
    )

    # ========================================================
    # モデル追加
    # ========================================================

    def add_models():

        class_index = current_class_index[0]

        if class_index is None:

            messagebox.showwarning(
                "警告",
                "先にクラスを選択してください。",
                parent=root
            )

            return

        paths = filedialog.askopenfilenames(
            parent=root,
            title=(
                f"クラス {class_index} "
                f"「{class_names[class_index]}」"
                "で使用するYOLOモデルを選択"
            ),
            filetypes=[
                ("YOLO Model", "*.pt"),
                ("All Files", "*.*")
            ]
        )

        if not paths:
            return

        for path in paths:

            # 同じモデルを同じクラスに重複登録しない
            if path not in model_assignments[class_index]:

                model_assignments[class_index].append(path)

            # 全体モデル一覧
            if path not in all_model_paths:

                all_model_paths.append(path)

        update_model_list()

    # ========================================================
    # モデル削除
    # ========================================================

    def remove_models():

        class_index = current_class_index[0]

        if class_index is None:

            messagebox.showwarning(
                "警告",
                "先にクラスを選択してください。",
                parent=root
            )

            return

        selected = model_listbox.curselection()

        if not selected:

            messagebox.showwarning(
                "警告",
                "削除するモデルを選択してください。",
                parent=root
            )

            return

        for i in reversed(selected):

            del model_assignments[class_index][i]

        update_model_list()

    # ========================================================
    # 全削除
    # ========================================================

    def clear_models():

        class_index = current_class_index[0]

        if class_index is None:

            messagebox.showwarning(
                "警告",
                "先にクラスを選択してください。",
                parent=root
            )

            return

        model_assignments[class_index].clear()

        update_model_list()

    # ========================================================
    # ボタン
    # ========================================================

    button_frame = tk.Frame(right_frame)
    button_frame.pack(pady=10)

    tk.Button(
        button_frame,
        text="モデルを追加",
        width=18,
        height=2,
        command=add_models
    ).grid(
        row=0,
        column=0,
        padx=5
    )

    tk.Button(
        button_frame,
        text="選択を削除",
        width=18,
        height=2,
        command=remove_models
    ).grid(
        row=0,
        column=1,
        padx=5
    )

    tk.Button(
        button_frame,
        text="このクラスを全削除",
        width=18,
        height=2,
        command=clear_models
    ).grid(
        row=0,
        column=2,
        padx=5
    )

    # ========================================================
    # 設定状況
    # ========================================================

    status_label = tk.Label(
        root,
        text="",
        font=("Arial", 10)
    )

    status_label.pack(
        pady=5
    )

    def update_status():

        total = 0

        for paths in model_assignments.values():
            total += len(paths)

        status_label.config(
            text=f"モデル割り当て数: {total}"
        )

        root.after(
            300,
            update_status
        )

    update_status()

    # ========================================================
    # 決定
    # ========================================================

    def confirm():

        # 1つもモデルがない場合
        total = 0

        for paths in model_assignments.values():
            total += len(paths)

        if total == 0:

            messagebox.showwarning(
                "モデル未選択",
                "モデルが1つも選択されていません。\n\n"
                "クラスを選択して「モデルを追加」から\n"
                ".ptモデルを選択してください。",
                parent=root
            )

            return

        # モデル未設定クラスを確認
        empty_classes = []

        for i, paths in model_assignments.items():

            if not paths:

                empty_classes.append(
                    f"class {i}: {class_names[i]}"
                )

        if empty_classes:

            answer = messagebox.askyesno(
                "モデル未設定",
                "以下のクラスにはモデルが設定されていません。\n\n"
                + "\n".join(empty_classes)
                + "\n\n"
                "このまま進みますか？",
                parent=root
            )

            if not answer:
                return

        root.destroy()

    tk.Button(
        root,
        text="モデル設定を決定",
        width=35,
        height=2,
        font=("Arial", 13, "bold"),
        command=confirm
    ).pack(
        pady=10
    )

    # ========================================================
    # 最初のクラスを選択
    # ========================================================

    if len(class_names) > 0:

        class_listbox.selection_set(0)

        class_listbox.activate(0)

        current_class_index[0] = 0

        update_model_list()

    root.mainloop()

    return model_assignments


# ============================================================
# Dataset保存先選択
# ============================================================

def select_dataset_folder():

    root = tk.Tk()
    root.withdraw()

    folder = filedialog.askdirectory(
        title="datasetを作成する場所を選択してください"
    )

    root.destroy()

    return folder


# ============================================================
# YAML生成
# ============================================================

def create_yaml(
    dataset_dir,
    class_names
):

    yaml_path = os.path.join(
        dataset_dir,
        "data.yaml"
    )

    with open(
        yaml_path,
        "w",
        encoding="utf-8"
    ) as f:

        f.write(
            "path: /content/dataset\n"
        )

        f.write(
            "train: images/train\n"
        )

        f.write(
            "val: images/val\n\n"
        )

        f.write(
            f"nc: {len(class_names)}\n\n"
        )

        f.write(
            "names:\n"
        )

        for i, name in enumerate(class_names):

            # YAMLで安全に扱えるようクォート
            safe_name = str(name).replace(
                "'",
                "''"
            )

            f.write(
                f"  {i}: '{safe_name}'\n"
            )

    return yaml_path


# ============================================================
# 操作説明
# ============================================================

def add_instructions(
    img,
    class_names,
    current_class
):

    instructions = [
        "Left Drag : Add box",
        "Shift + Left Drag : Delete box",
        "g : YOLO auto annotate",
        "s : Save",
        "n : Next",
        "z : Previous",
        "c : Clear",
        "ESC : Exit"
    ]

    y = 20

    for text in instructions:

        cv2.putText(
            img,
            text,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

        y += 20

    y += 10

    if current_class < len(class_names):

        current_name = class_names[current_class]

        text = (
            f"CURRENT CLASS: "
            f"[{current_class + 1}] "
            f"class {current_class}: "
            f"{current_name}"
        )

        cv2.putText(
            img,
            text,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2,
            cv2.LINE_AA
        )

        y += 30

    for i, name in enumerate(class_names):

        key_number = i + 1

        if i == current_class:

            text = (
                f"> {key_number}: "
                f"class {i} - {name}"
            )

        else:

            text = (
                f"  {key_number}: "
                f"class {i} - {name}"
            )

        cv2.putText(
            img,
            text,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 255),
            1,
            cv2.LINE_AA
        )

        y += 20

    return img


# ============================================================
# 再描画
# ============================================================

def redraw(
    current_img,
    boxes,
    class_names,
    current_class,
    show_instructions=True,
    cursor_x=None,
    cursor_y=None
):

    if current_img is None:
        return

    img = current_img.copy()

    for box in boxes:

        x1, y1, x2, y2, class_id = box

        cv2.rectangle(
            img,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        label = (
            f"{class_id}: "
            f"{class_names[class_id]}"
        )

        cv2.putText(
            img,
            label,
            (x1, max(y1 - 5, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA
        )

    if cursor_x is not None and cursor_y is not None:

        cv2.line(
            img,
            (cursor_x, 0),
            (cursor_x, img.shape[0] - 1),
            (255, 0, 255),
            1
        )

        cv2.line(
            img,
            (0, cursor_y),
            (img.shape[1] - 1, cursor_y),
            (255, 0, 255),
            1
        )

    if show_instructions:

        add_instructions(
            img,
            class_names,
            current_class
        )

    cv2.imshow(
        WINDOW_NAME,
        img
    )


# ============================================================
# ボックス重複判定
# ============================================================

def boxes_overlap(
    box1,
    box2
):

    x1, y1, x2, y2 = box1[:4]

    a1, b1, a2, b2 = box2[:4]

    return not (
        x2 < a1
        or x1 > a2
        or y2 < b1
        or y1 > b2
    )


# ============================================================
# Dataset作成
# ============================================================

def create_dataset(
    images_dir,
    labels_dir,
    dataset_dir
):

    dataset_images = os.path.join(
        dataset_dir,
        "images"
    )

    dataset_labels = os.path.join(
        dataset_dir,
        "labels"
    )

    images_train = os.path.join(
        dataset_images,
        "train"
    )

    images_val = os.path.join(
        dataset_images,
        "val"
    )

    labels_train = os.path.join(
        dataset_labels,
        "train"
    )

    labels_val = os.path.join(
        dataset_labels,
        "val"
    )

    os.makedirs(
        images_train,
        exist_ok=True
    )

    os.makedirs(
        images_val,
        exist_ok=True
    )

    os.makedirs(
        labels_train,
        exist_ok=True
    )

    os.makedirs(
        labels_val,
        exist_ok=True
    )

    IMAGE_EXTENSIONS = (
        ".jpg",
        ".jpeg",
        ".png",
        ".bmp",
        ".webp",
        ".JPG",
        ".JPEG",
        ".PNG",
        ".BMP",
        ".WEBP"
    )

    image_files = [
        file
        for file in os.listdir(images_dir)
        if file.endswith(IMAGE_EXTENSIONS)
    ]

    if not image_files:

        print("画像がありません。")

        return False, 0, 0

    valid_pairs = []

    missing_labels = []

    for image_file in image_files:

        base_name = os.path.splitext(
            image_file
        )[0]

        label_file = base_name + ".txt"

        label_path = os.path.join(
            labels_dir,
            label_file
        )

        if os.path.exists(label_path):

            valid_pairs.append(
                (
                    image_file,
                    label_file
                )
            )

        else:

            missing_labels.append(
                image_file
            )

    print()
    print("=" * 60)
    print("Dataset作成")
    print("=" * 60)

    print(
        f"画像: {len(image_files)}"
    )

    print(
        f"画像＋ラベル: {len(valid_pairs)}"
    )

    print(
        f"ラベルなし: {len(missing_labels)}"
    )

    if not valid_pairs:

        messagebox.showerror(
            "エラー",
            "画像に対応するラベルがありません。"
        )

        return False, 0, 0

    random.seed(RANDOM_SEED)

    random.shuffle(valid_pairs)

    total = len(valid_pairs)

    if total == 1:

        val_count = 0

    else:

        val_count = max(
            1,
            int(total * VAL_RATIO)
        )

        if val_count >= total:

            val_count = total - 1

    val_pairs = valid_pairs[:val_count]

    train_pairs = valid_pairs[val_count:]

    print(
        f"全データ: {total}"
    )

    print(
        f"Train: {len(train_pairs)}"
    )

    print(
        f"Val: {len(val_pairs)}"
    )

    def copy_pair(
        image_file,
        label_file,
        image_destination,
        label_destination
    ):

        source_image = os.path.join(
            images_dir,
            image_file
        )

        destination_image = os.path.join(
            image_destination,
            image_file
        )

        source_label = os.path.join(
            labels_dir,
            label_file
        )

        destination_label = os.path.join(
            label_destination,
            label_file
        )

        shutil.copy2(
            source_image,
            destination_image
        )

        shutil.copy2(
            source_label,
            destination_label
        )

    print()
    print(
        "Trainデータをコピーしています..."
    )

    for image_file, label_file in train_pairs:

        copy_pair(
            image_file,
            label_file,
            images_train,
            labels_train
        )

    print(
        "Valデータをコピーしています..."
    )

    for image_file, label_file in val_pairs:

        copy_pair(
            image_file,
            label_file,
            images_val,
            labels_val
        )

    print()
    print("=" * 60)
    print("Dataset作成完了")
    print("=" * 60)

    return True, len(train_pairs), len(val_pairs)


# ============================================================
# メイン
# ============================================================

def main():

    # ========================================================
    # ① クラス設定
    # ========================================================

    class_names = select_classes()

    if not class_names:

        print(
            "クラスが設定されませんでした。"
        )

        return

    print()
    print("=" * 60)
    print("クラス設定")
    print("=" * 60)

    for i, name in enumerate(class_names):

        print(
            f"{i}: {name}"
        )

    # ========================================================
    # ② クラスごとのモデル設定
    # ========================================================

    model_assignments = select_models_for_classes(
        class_names
    )

    if model_assignments is None:

        print(
            "モデル設定がキャンセルされました。"
        )

        return

    print()
    print("=" * 60)
    print("クラス別モデル設定")
    print("=" * 60)

    for class_id, model_paths in model_assignments.items():

        print()
        print(
            f"class {class_id}: "
            f"{class_names[class_id]}"
        )

        if not model_paths:

            print(
                "  → モデルなし"
            )

        else:

            for model_path in model_paths:

                print(
                    f"  → {os.path.basename(model_path)}"
                )

    # ========================================================
    # ③ Dataset保存先
    # ========================================================

    dataset_parent = select_dataset_folder()

    if not dataset_parent:

        print(
            "Dataset保存先が選択されませんでした。"
        )

        return

    dataset_dir = os.path.join(
        dataset_parent,
        "dataset"
    )

    os.makedirs(
        dataset_dir,
        exist_ok=True
    )

    print()
    print(
        "Dataset作成先:"
    )

    print(
        os.path.abspath(dataset_dir)
    )

    # ========================================================
    # ④ モデルを実際に読み込む
    # ========================================================

    all_model_paths = []

    for paths in model_assignments.values():

        for path in paths:

            if path not in all_model_paths:

                all_model_paths.append(path)

    models = {}

    print()
    print(
        "=" * 60
    )

    print(
        "YOLOモデルを読み込んでいます..."
    )

    print(
        "=" * 60
    )

    for model_path in all_model_paths:

        print()
        print(
            f"読み込み中: "
            f"{os.path.basename(model_path)}"
        )

        try:

            model = YOLO(model_path)

            models[model_path] = model

            print(
                "  → 読み込み成功"
            )

        except Exception as e:

            print(
                "  → 読み込み失敗"
            )

            print(
                f"  → {e}"
            )

    if not models:

        messagebox.showerror(
            "エラー",
            "YOLOモデルを1つも読み込めませんでした。"
        )

        return

    # ========================================================
    # ⑤ labelsフォルダー
    # ========================================================

    os.makedirs(
        LABEL_DIR,
        exist_ok=True
    )

    # ========================================================
    # ⑥ 画像検索
    # ========================================================

    print()
    print(
        "画像を検索しています..."
    )

    img_list = []

    for ext in [
        "*.jpg",
        "*.jpeg",
        "*.png",
        "*.bmp",
        "*.webp",
        "*.JPG",
        "*.JPEG",
        "*.PNG",
        "*.BMP",
        "*.WEBP"
    ]:

        img_list.extend(
            glob.glob(
                os.path.join(
                    IMAGE_DIR,
                    "**",
                    ext
                ),
                recursive=True
            )
        )

    img_list = sorted(
        list(
            set(img_list)
        )
    )

    if not img_list:

        messagebox.showerror(
            "エラー",
            "imagesフォルダーに画像がありません。"
        )

        return

    print(
        f"{len(img_list)} 枚の画像を発見しました。"
    )

    # ========================================================
    # アノテーション変数
    # ========================================================

    current_img = None

    boxes = []

    current_class = 0

    show_instructions = True

    drawing = False

    deleting = False

    start_x = 0

    start_y = 0

    cursor_x = None

    cursor_y = None

    # ========================================================
    # OpenCV
    # ========================================================

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    # ========================================================
    # マウス処理
    # ========================================================

    def draw_rectangle(
        event,
        x,
        y,
        flags,
        param
    ):

        nonlocal drawing
        nonlocal deleting
        nonlocal start_x
        nonlocal start_y
        nonlocal cursor_x
        nonlocal cursor_y

        if current_img is None:

            return

        cursor_x = x
        cursor_y = y

        # ----------------------------------------------------
        # 左クリック
        # ----------------------------------------------------

        if event == cv2.EVENT_LBUTTONDOWN:

            start_x = x
            start_y = y

            if flags & cv2.EVENT_FLAG_SHIFTKEY:

                deleting = True
                drawing = False

            else:

                drawing = True
                deleting = False

        # ----------------------------------------------------
        # マウス移動
        # ----------------------------------------------------

        elif event == cv2.EVENT_MOUSEMOVE:

            if not drawing and not deleting:

                redraw(
                    current_img,
                    boxes,
                    class_names,
                    current_class,
                    show_instructions,
                    cursor_x,
                    cursor_y
                )

                return

            img_copy = current_img.copy()

            for box in boxes:

                x1, y1, x2, y2, class_id = box

                cv2.rectangle(
                    img_copy,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    img_copy,
                    f"{class_id}: {class_names[class_id]}",
                    (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA
                )

            if drawing:

                cv2.rectangle(
                    img_copy,
                    (start_x, start_y),
                    (x, y),
                    (0, 255, 0),
                    2
                )

            elif deleting:

                cv2.rectangle(
                    img_copy,
                    (start_x, start_y),
                    (x, y),
                    (0, 0, 255),
                    2
                )

            cv2.line(
                img_copy,
                (cursor_x, 0),
                (cursor_x, img_copy.shape[0] - 1),
                (255, 0, 255),
                1
            )

            cv2.line(
                img_copy,
                (0, cursor_y),
                (img_copy.shape[1] - 1, cursor_y),
                (255, 0, 255),
                1
            )

            if show_instructions:

                add_instructions(
                    img_copy,
                    class_names,
                    current_class
                )

            cv2.imshow(
                WINDOW_NAME,
                img_copy
            )

        # ----------------------------------------------------
        # 左クリックを離す
        # ----------------------------------------------------

        elif event == cv2.EVENT_LBUTTONUP:

            end_x = x
            end_y = y

            # =================================================
            # ボックス追加
            # =================================================

            if drawing:

                if (
                    abs(start_x - end_x) > 2
                    and
                    abs(start_y - end_y) > 2
                ):

                    x1 = min(
                        start_x,
                        end_x
                    )

                    y1 = min(
                        start_y,
                        end_y
                    )

                    x2 = max(
                        start_x,
                        end_x
                    )

                    y2 = max(
                        start_y,
                        end_y
                    )

                    # ドラッグ開始時のクラス
                    boxes.append(
                        (
                            x1,
                            y1,
                            x2,
                            y2,
                            current_class
                        )
                    )

            # =================================================
            # 削除
            # =================================================

            elif deleting:

                delete_rect = (
                    min(start_x, end_x),
                    min(start_y, end_y),
                    max(start_x, end_x),
                    max(start_y, end_y)
                )

                boxes[:] = [
                    box
                    for box in boxes
                    if not boxes_overlap(
                        box,
                        delete_rect
                    )
                ]

            drawing = False
            deleting = False

            redraw(
                current_img,
                boxes,
                class_names,
                current_class,
                show_instructions,
                cursor_x,
                cursor_y
            )

    cv2.setMouseCallback(
        WINDOW_NAME,
        draw_rectangle
    )

    # ========================================================
    # アノテーション開始
    # ========================================================

    print()
    print("=" * 60)
    print("アノテーション開始")
    print("=" * 60)

    print()
    print("1～9 : クラス変更")
    print("Left Drag : 選択中クラスでボックス追加")
    print("Shift + Left Drag : ボックス削除")
    print("g : クラスに割り当てたYOLOモデルで自動検出")
    print("s : 保存して次へ")
    print("n : 保存せず次へ")
    print("z : 前の画像")
    print("c : 全削除")
    print("i : 操作説明の表示/非表示")
    print("ESC : 終了")

    # ========================================================
    # 画像ループ
    # ========================================================

    index = 0

    while index < len(img_list):

        img_path = img_list[index]

        img_name = os.path.basename(
            img_path
        )

        print()
        print(
            f"Annotating: "
            f"{img_name} "
            f"({index + 1}/{len(img_list)})"
        )

        current_img = cv2.imread(
            img_path
        )

        if current_img is None:

            print(
                "画像を読み込めませんでした。"
            )

            index += 1

            continue

        h, w = current_img.shape[:2]

        print(
            f"Image size: {w} x {h}"
        )

        boxes = []

        current_class = 0

        cv2.resizeWindow(
            WINDOW_NAME,
            w,
            h
        )

        redraw(
            current_img,
            boxes,
            class_names,
            current_class,
            show_instructions,
            cursor_x,
            cursor_y
        )

        # ====================================================
        # キー入力
        # ====================================================

        while True:

            key = cv2.waitKey(1) & 0xFF

            # =================================================
            # 1～9 クラス変更
            # =================================================

            if ord("1") <= key <= ord("9"):

                selected_class = (
                    key - ord("1")
                )

                if selected_class < len(class_names):

                    current_class = selected_class

                    print(
                        f"現在のクラス: "
                        f"{current_class} "
                        f"({class_names[current_class]})"
                    )

                    assigned = model_assignments.get(
                        current_class,
                        []
                    )

                    if assigned:

                        print(
                            "使用モデル:"
                        )

                        for path in assigned:

                            print(
                                f"  {os.path.basename(path)}"
                            )

                    else:

                        print(
                            "このクラスにはモデルが設定されていません。"
                        )

                    redraw(
                        current_img,
                        boxes,
                        class_names,
                        current_class,
                        show_instructions,
                        cursor_x,
                        cursor_y
                    )

            # =================================================
            # 操作説明の表示切り替え
            # =================================================

            elif key == ord("i"):

                show_instructions = not show_instructions

                print(
                    "操作説明: "
                    f"{'表示' if show_instructions else '非表示'}"
                )

                redraw(
                    current_img,
                    boxes,
                    class_names,
                    current_class,
                    show_instructions,
                    cursor_x,
                    cursor_y
                )

            # =================================================
            # YOLO自動アノテーション
            # =================================================

            elif key == ord("g"):

                print()
                print(
                    "=" * 50
                )

                print(
                    f"YOLO自動アノテーション"
                )

                print(
                    f"対象クラス: "
                    f"{current_class} "
                    f"({class_names[current_class]})"
                )

                print(
                    "=" * 50
                )

                assigned_models = model_assignments.get(
                    current_class,
                    []
                )

                if not assigned_models:

                    print(
                        "このクラスにはモデルが設定されていません。"
                    )

                    messagebox.showwarning(
                        "モデル未設定",
                        f"クラス {current_class} "
                        f"「{class_names[current_class]}」には\n"
                        "YOLOモデルが設定されていません。",
                    )

                    continue

                # 現在のクラスの既存ボックスだけを削除
                boxes[:] = [
                    box
                    for box in boxes
                    if box[4] != current_class
                ]

                for model_path in assigned_models:

                    if model_path not in models:

                        print(
                            f"モデル読み込み失敗: "
                            f"{model_path}"
                        )

                        continue

                    model = models[model_path]

                    print()
                    print(
                        f"モデル: "
                        f"{os.path.basename(model_path)}"
                    )

                    try:

                        results = model(
                            current_img,
                            conf=CONF_THRES,
                            verbose=False
                        )

                        detected_count = 0

                        for result in results:

                            for detected_box in result.boxes:

                                x1, y1, x2, y2 = (
                                    detected_box.xyxy[
                                        0
                                    ].tolist()
                                )

                                # ---------------------------------
                                # 重要
                                #
                                # このモデルは現在選択中のクラス
                                # のために使用するため、
                                # 検出結果のクラス番号に関係なく
                                # current_classとして保存
                                # ---------------------------------

                                boxes.append(
                                    (
                                        int(x1),
                                        int(y1),
                                        int(x2),
                                        int(y2),
                                        current_class
                                    )
                                )

                                detected_count += 1

                        print(
                            f"検出数: {detected_count}"
                        )

                    except Exception as e:

                        print(
                            f"モデル実行エラー: {e}"
                        )

                print()
                print(
                    f"合計ボックス数: {len(boxes)}"
                )

                redraw(
                    current_img,
                    boxes,
                    class_names,
                    current_class,
                    show_instructions,
                    cursor_x,
                    cursor_y
                )

            # =================================================
            # 保存
            # =================================================

            elif key == ord("s"):

                label_path = os.path.join(
                    LABEL_DIR,
                    os.path.splitext(
                        img_name
                    )[0] + ".txt"
                )

                with open(
                    label_path,
                    "w",
                    encoding="utf-8"
                ) as f:

                    for box in boxes:

                        x1, y1, x2, y2, class_id = box

                        x_center = (
                            (x1 + x2) / 2
                        ) / w

                        y_center = (
                            (y1 + y2) / 2
                        ) / h

                        box_width = (
                            x2 - x1
                        ) / w

                        box_height = (
                            y2 - y1
                        ) / h

                        f.write(
                            f"{class_id} "
                            f"{x_center:.6f} "
                            f"{y_center:.6f} "
                            f"{box_width:.6f} "
                            f"{box_height:.6f}\n"
                        )

                print(
                    f"Saved: {label_path}"
                )

                print(
                    f"Annotations: {len(boxes)}"
                )

                index += 1

                break

            # =================================================
            # 保存せず次へ
            # =================================================

            elif key == ord("n"):

                print(
                    "保存せず次の画像へ移動"
                )

                index += 1

                break

            # =================================================
            # 全削除
            # =================================================

            elif key == ord("c"):

                boxes.clear()

                print(
                    "すべてのボックスを削除しました。"
                )

                redraw(
                    current_img,
                    boxes,
                    class_names,
                    current_class,
                    show_instructions,
                    cursor_x,
                    cursor_y
                )

            # =================================================
            # 前の画像
            # =================================================

            elif key == ord("z"):

                if index > 0:

                    index -= 1

                else:

                    print(
                        "これ以上前の画像はありません。"
                    )

                break

            # =================================================
            # ESC
            # =================================================

            elif key == 27:

                print()
                print(
                    "アノテーションを終了します。"
                )

                cv2.destroyAllWindows()

                return

    # ========================================================
    # OpenCV終了
    # ========================================================

    cv2.destroyAllWindows()

    # ========================================================
    # Dataset作成
    # ========================================================

    print()
    print("=" * 60)
    print("アノテーション完了")
    print("=" * 60)

    print(
        "Train / Val の振り分けを開始します。"
    )

    success, train_count, val_count = create_dataset(
        IMAGE_DIR,
        LABEL_DIR,
        dataset_dir
    )

    if not success:

        return

    # ========================================================
    # YAML
    # ========================================================

    yaml_path = create_yaml(
        dataset_dir,
        class_names
    )

    # ========================================================
    # 完了
    # ========================================================

    print()
    print("=" * 60)
    print("すべて完了")
    print("=" * 60)

    print()
    print(
        "Dataset:"
    )

    print(
        os.path.abspath(dataset_dir)
    )

    print()
    print(
        "YAML:"
    )

    print(
        os.path.abspath(yaml_path)
    )

    print()
    print(
        f"Train: {train_count} 枚"
    )

    print(
        f"Val: {val_count} 枚"
    )

    messagebox.showinfo(
        "Dataset完成",
        "YOLO Datasetの作成が完了しました。\n\n"
        f"Dataset:\n"
        f"{os.path.abspath(dataset_dir)}\n\n"
        f"YAML:\n"
        f"{os.path.abspath(yaml_path)}\n\n"
        f"Train: {train_count} 枚\n"
        f"Val: {val_count} 枚\n\n"
        "Train / Valへの振り分けも完了しています。"
    )


# ============================================================
# 実行
# ============================================================

if __name__ == "__main__":

    main()
