import cv2
import os
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from pathlib import Path
import threading


# ============================================================
# 設定
# ============================================================

# 保存画像形式
IMAGE_EXT = ".jpg"

# JPEG品質
JPEG_QUALITY = 95


# ============================================================
# メインGUI
# ============================================================

class VideoToImageApp:

    def __init__(self, root):

        self.root = root

        self.root.title("動画 → 画像変換")

        screen_height = self.root.winfo_screenheight()
        window_height = min(800, max(650, screen_height - 80))

        self.root.geometry(f"900x{window_height}")

        self.root.minsize(800, 650)


        # ----------------------------------------------------
        # 変数
        # ----------------------------------------------------

        self.video_paths = []

        self.output_dir = ""

        self.processing = False


        self.frame_interval = tk.IntVar(
            value=3
        )

        self.start_number = tk.IntVar(
            value=1
        )

        self.progress_value = tk.DoubleVar(
            value=0
        )


        # ----------------------------------------------------
        # GUI作成
        # ----------------------------------------------------

        self.create_widgets()


    # ========================================================
    # GUI
    # ========================================================

    def create_widgets(self):

        # ----------------------------------------------------
        # タイトル
        # ----------------------------------------------------

        title = tk.Label(
            self.root,
            text="動画 → 画像変換",
            font=("Yu Gothic UI", 24, "bold")
        )

        title.pack(
            pady=(8, 2)
        )


        subtitle = tk.Label(
            self.root,
            text="動画から指定した間隔で画像を抽出します",
            font=("Yu Gothic UI", 11)
        )

        subtitle.pack(
            pady=(0, 8)
        )


        # ====================================================
        # 動画選択
        # ====================================================

        video_frame = tk.LabelFrame(
            self.root,
            text=" ① 動画を選択 ",
            font=("Yu Gothic UI", 11, "bold"),
            padx=15,
            pady=8
        )

        video_frame.pack(
            fill="both",
            expand=True,
            padx=30,
            pady=3
        )


        # 動画選択ボタン

        self.select_video_button = tk.Button(
            video_frame,
            text="動画を選択",
            font=("Yu Gothic UI", 11, "bold"),
            width=15,
            height=2,
            command=self.select_videos
        )

        self.select_video_button.pack(
            anchor="w"
        )


        # 動画リスト

        list_frame = tk.Frame(
            video_frame
        )

        list_frame.pack(
            fill="both",
            expand=True,
            pady=(5, 0)
        )


        scrollbar = tk.Scrollbar(
            list_frame
        )

        scrollbar.pack(
            side="right",
            fill="y"
        )


        self.video_listbox = tk.Listbox(
            list_frame,
            font=("Consolas", 10),
            height=6,
            yscrollcommand=scrollbar.set,
            selectmode=tk.EXTENDED
        )

        self.video_listbox.pack(
            side="left",
            fill="both",
            expand=True
        )


        scrollbar.config(
            command=self.video_listbox.yview
        )


        # ====================================================
        # 設定
        # ====================================================

        setting_frame = tk.LabelFrame(
            self.root,
            text=" ② 変換設定 ",
            font=("Yu Gothic UI", 11, "bold"),
            padx=15,
            pady=8
        )

        setting_frame.pack(
            fill="x",
            padx=30,
            pady=5
        )


        # ----------------------------------------------------
        # フレーム間隔
        # ----------------------------------------------------

        frame_interval_label = tk.Label(
            setting_frame,
            text="何フレームに1枚保存：",
            font=("Yu Gothic UI", 11)
        )

        frame_interval_label.grid(
            row=0,
            column=0,
            sticky="w",
            padx=(0, 10),
            pady=5
        )


        self.frame_interval_spinbox = tk.Spinbox(
            setting_frame,
            from_=1,
            to=9999,
            textvariable=self.frame_interval,
            width=10,
            font=("Yu Gothic UI", 11)
        )

        self.frame_interval_spinbox.grid(
            row=0,
            column=1,
            sticky="w"
        )


        tk.Label(
            setting_frame,
            text="フレーム",
            font=("Yu Gothic UI", 11)
        ).grid(
            row=0,
            column=2,
            sticky="w",
            padx=5
        )


        # ----------------------------------------------------
        # 連番開始番号
        # ----------------------------------------------------

        start_number_label = tk.Label(
            setting_frame,
            text="連番の開始番号：",
            font=("Yu Gothic UI", 11)
        )

        start_number_label.grid(
            row=1,
            column=0,
            sticky="w",
            padx=(0, 10),
            pady=5
        )


        self.start_number_spinbox = tk.Spinbox(
            setting_frame,
            from_=0,
            to=999999999,
            textvariable=self.start_number,
            width=10,
            font=("Yu Gothic UI", 11)
        )

        self.start_number_spinbox.grid(
            row=1,
            column=1,
            sticky="w"
        )


        tk.Label(
            setting_frame,
            text="番から開始",
            font=("Yu Gothic UI", 11)
        ).grid(
            row=1,
            column=2,
            sticky="w",
            padx=5
        )


        # ====================================================
        # 保存先
        # ====================================================

        output_frame = tk.LabelFrame(
            self.root,
            text=" ③ 保存先 ",
            font=("Yu Gothic UI", 11, "bold"),
            padx=15,
            pady=8
        )

        output_frame.pack(
            fill="x",
            padx=30,
            pady=3
        )


        self.output_label = tk.Label(
            output_frame,
            text="保存先が選択されていません",
            anchor="w",
            font=("Yu Gothic UI", 10),
            relief="sunken",
            padx=10,
            pady=5
        )

        self.output_label.pack(
            side="left",
            fill="x",
            expand=True
        )


        self.select_output_button = tk.Button(
            output_frame,
            text="保存先を選択",
            font=("Yu Gothic UI", 10, "bold"),
            width=15,
            command=self.select_output_folder
        )

        self.select_output_button.pack(
            side="right",
            padx=(10, 0)
        )


        # ====================================================
        # 進捗状況
        # ====================================================

        progress_frame = tk.LabelFrame(
            self.root,
            text=" 処理状況 ",
            font=("Yu Gothic UI", 11, "bold"),
            padx=15,
            pady=6
        )

        progress_frame.pack(
            fill="x",
            padx=30,
            pady=5
        )


        self.status_label = tk.Label(
            progress_frame,
            text="準備完了",
            anchor="w",
            font=("Yu Gothic UI", 10)
        )

        self.status_label.pack(
            fill="x"
        )


        self.progress_bar = ttk.Progressbar(
            progress_frame,
            variable=self.progress_value,
            maximum=100,
            mode="determinate"
        )

        self.progress_bar.pack(
            fill="x",
            pady=(5, 0)
        )


        # ====================================================
        # 開始ボタン
        # ====================================================

        self.start_button = tk.Button(
            self.root,
            text="画像変換を開始",
            font=("Yu Gothic UI", 14, "bold"),
            width=20,
            height=3,
            command=self.start_processing
        )

        self.start_button.pack(
            pady=(3, 8)
        )


    # ========================================================
    # 動画選択
    # ========================================================

    def select_videos(self):

        video_paths = filedialog.askopenfilenames(

            title="処理する動画を選択してください",

            filetypes=[
                (
                    "Video Files",
                    "*.mp4 *.avi *.mov *.mkv *.wmv *.m4v *.webm"
                ),
                (
                    "MP4",
                    "*.mp4"
                ),
                (
                    "All Files",
                    "*.*"
                )
            ]
        )


        if not video_paths:

            return


        self.video_paths = list(
            video_paths
        )


        # リストをクリア

        self.video_listbox.delete(
            0,
            tk.END
        )


        # 動画を表示

        for i, path in enumerate(
            self.video_paths,
            1
        ):

            filename = Path(path).name

            self.video_listbox.insert(
                tk.END,
                f"{i}. {filename}"
            )


        self.status_label.config(
            text=f"{len(self.video_paths)}本の動画を選択しました"
        )


    # ========================================================
    # 保存先選択
    # ========================================================

    def select_output_folder(self):

        folder = filedialog.askdirectory(

            title="画像の保存先フォルダーを選択してください"
        )


        if not folder:

            return


        self.output_dir = folder


        self.output_label.config(
            text=self.output_dir
        )


    # ========================================================
    # 入力値チェック
    # ========================================================

    def validate_settings(self):

        # ----------------------------------------------------
        # 動画
        # ----------------------------------------------------

        if not self.video_paths:

            messagebox.showwarning(
                "動画未選択",
                "処理する動画を選択してください。"
            )

            return False


        # ----------------------------------------------------
        # フレーム間隔
        # ----------------------------------------------------

        try:

            interval = int(
                self.frame_interval.get()
            )

        except:

            messagebox.showerror(
                "入力エラー",
                "フレーム間隔には整数を入力してください。"
            )

            return False


        if interval < 1:

            messagebox.showerror(
                "入力エラー",
                "フレーム間隔は1以上にしてください。"
            )

            return False


        # ----------------------------------------------------
        # 開始番号
        # ----------------------------------------------------

        try:

            start_number = int(
                self.start_number.get()
            )

        except:

            messagebox.showerror(
                "入力エラー",
                "連番開始番号には整数を入力してください。"
            )

            return False


        if start_number < 0:

            messagebox.showerror(
                "入力エラー",
                "連番開始番号は0以上にしてください。"
            )

            return False


        # ----------------------------------------------------
        # 保存先
        # ----------------------------------------------------

        if not self.output_dir:

            messagebox.showwarning(
                "保存先未選択",
                "画像の保存先フォルダーを選択してください。"
            )

            return False


        return True


    # ========================================================
    # 処理開始
    # ========================================================

    def start_processing(self):

        if self.processing:

            return


        if not self.validate_settings():

            return


        # ----------------------------------------------------
        # 設定取得
        # ----------------------------------------------------

        interval = int(
            self.frame_interval.get()
        )

        start_number = int(
            self.start_number.get()
        )


        # ----------------------------------------------------
        # 上書き確認
        # ----------------------------------------------------

        first_filename = (
            f"{start_number}{IMAGE_EXT}"
        )

        first_path = os.path.join(
            self.output_dir,
            first_filename
        )


        if os.path.exists(first_path):

            result = messagebox.askyesno(
                "上書き確認",
                f"{first_filename} がすでに存在します。\n\n"
                "既存の画像を上書きする可能性があります。\n"
                "続行しますか？"
            )

            if not result:

                return


        # ----------------------------------------------------
        # 処理状態
        # ----------------------------------------------------

        self.processing = True


        self.start_button.config(
            state="disabled"
        )

        self.select_video_button.config(
            state="disabled"
        )

        self.select_output_button.config(
            state="disabled"
        )


        self.progress_value.set(
            0
        )


        # ----------------------------------------------------
        # 別スレッドで処理
        # ----------------------------------------------------

        thread = threading.Thread(

            target=self.process_videos,

            args=(
                interval,
                start_number
            ),

            daemon=True
        )

        thread.start()


    # ========================================================
    # 動画処理
    # ========================================================

    def process_videos(
        self,
        frame_interval,
        image_number
    ):

        total_saved = 0

        total_videos = len(
            self.video_paths
        )


        try:

            # ------------------------------------------------
            # 保存先作成
            # ------------------------------------------------

            os.makedirs(
                self.output_dir,
                exist_ok=True
            )


            # =================================================
            # 動画ごとに処理
            # =================================================

            for video_index, video_path in enumerate(
                self.video_paths,
                1
            ):

                filename = Path(
                    video_path
                ).name


                # ------------------------------------------------
                # GUI更新
                # ------------------------------------------------

                self.root.after(
                    0,
                    self.update_status,
                    f"動画 {video_index}/{total_videos}: {filename}"
                )


                # ------------------------------------------------
                # 動画を開く
                # ------------------------------------------------

                cap = cv2.VideoCapture(
                    video_path
                )


                if not cap.isOpened():

                    self.root.after(
                        0,
                        self.update_status,
                        f"動画を開けませんでした: {filename}"
                    )

                    continue


                # ------------------------------------------------
                # 動画情報
                # ------------------------------------------------

                total_frames = int(
                    cap.get(
                        cv2.CAP_PROP_FRAME_COUNT
                    )
                )


                frame_count = 0

                video_saved = 0


                # =================================================
                # フレーム処理
                # =================================================

                while True:

                    ret, frame = cap.read()


                    if not ret:

                        break


                    # ------------------------------------------------
                    # 指定フレームごとに保存
                    # ------------------------------------------------

                    if frame_count % frame_interval == 0:

                        output_filename = (
                            f"{image_number}"
                            f"{IMAGE_EXT}"
                        )


                        save_path = os.path.join(
                            self.output_dir,
                            output_filename
                        )


                        success = cv2.imwrite(

                            save_path,

                            frame,

                            [
                                cv2.IMWRITE_JPEG_QUALITY,
                                JPEG_QUALITY
                            ]
                        )


                        if success:

                            image_number += 1

                            total_saved += 1

                            video_saved += 1


                    frame_count += 1


                    # ------------------------------------------------
                    # 進捗表示
                    # ------------------------------------------------

                    if total_frames > 0:

                        video_progress = (
                            frame_count /
                            total_frames
                        )


                        overall_progress = (

                            (
                                video_index - 1
                                +
                                video_progress
                            )
                            /
                            total_videos
                        ) * 100


                        self.root.after(
                            0,
                            self.update_progress,
                            overall_progress
                        )


                # ------------------------------------------------
                # 動画終了
                # ------------------------------------------------

                cap.release()


                self.root.after(
                    0,
                    self.update_status,
                    f"{filename} → {video_saved}枚保存"
                )


            # =====================================================
            # 完了
            # =====================================================

            last_number = (
                image_number - 1
            )


            self.root.after(
                0,
                self.processing_finished,
                total_saved,
                image_number - total_saved,
                last_number
            )


        except Exception as e:

            self.root.after(
                0,
                self.processing_error,
                str(e)
            )


    # ========================================================
    # ステータス更新
    # ========================================================

    def update_status(
        self,
        text
    ):

        self.status_label.config(
            text=text
        )


    # ========================================================
    # プログレスバー更新
    # ========================================================

    def update_progress(
        self,
        value
    ):

        self.progress_value.set(
            value
        )


    # ========================================================
    # 処理完了
    # ========================================================

    def processing_finished(
        self,
        total_saved,
        first_number,
        last_number
    ):

        self.processing = False


        self.start_button.config(
            state="normal"
        )

        self.select_video_button.config(
            state="normal"
        )

        self.select_output_button.config(
            state="normal"
        )


        self.progress_value.set(
            100
        )


        self.status_label.config(
            text="処理完了"
        )


        messagebox.showinfo(

            "完了",

            "動画の画像化が完了しました。\n\n"

            f"処理した動画: {len(self.video_paths)}本\n"

            f"保存した画像: {total_saved}枚\n"

            f"連番: {first_number} ～ {last_number}\n\n"

            f"保存先:\n{self.output_dir}"
        )


    # ========================================================
    # エラー
    # ========================================================

    def processing_error(
        self,
        error_message
    ):

        self.processing = False


        self.start_button.config(
            state="normal"
        )

        self.select_video_button.config(
            state="normal"
        )

        self.select_output_button.config(
            state="normal"
        )


        messagebox.showerror(

            "エラー",

            "動画の処理中にエラーが発生しました。\n\n"

            f"{error_message}"
        )


        self.status_label.config(
            text="エラーが発生しました"
        )


# ============================================================
# 実行
# ============================================================

if __name__ == "__main__":

    root = tk.Tk()

    app = VideoToImageApp(
        root
    )

    root.mainloop()
