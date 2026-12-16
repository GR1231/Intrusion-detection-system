#Egyszeru tkinter UI a python fileokhoz
from __future__ import annotations

import importlib.util
import queue
import threading
import traceback
from pathlib import Path
import pandas as pd
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

BASE_DIR = Path(__file__).resolve().parent
DETECTION_SCRIPT = BASE_DIR / "jelzorendszer_felismeres.py"
LEARNING_SCRIPT = BASE_DIR / "jelzorendszer_tanulas.py"


def load_module(module_name: str, file_path: Path):
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Nem található a szükséges programfájl:\n{file_path}\n"
            "Tedd az ids_gui.py mellé a két eredeti Python-fájlt."
        )
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"A modul nem tölthető be: {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class QueueWriter:
    """A háttérszál standard kimenetét biztonságosan továbbítja a Tkinternek."""
    def __init__(self, output_queue):
        self.output_queue = output_queue

    def write(self, text):
        if text:
            self.output_queue.put(("log", text))

    def flush(self):
        pass


class IDSApplication(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Hálózati behatolásészlelő rendszer")
        self.geometry("1180x850")
        self.minsize(940, 650)

        self.events = queue.Queue()
        self.busy = False
        self.detection_results = {}
        self.selected_detection_model = tk.StringVar()
        self.learning_images = []
        self._image_refs = []

        self._configure_style()
        self._build_interface()
        self.after(100, self._process_events)

    def _configure_style(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Header.TLabel", font=("Segoe UI", 19, "bold"))
        style.configure("Subheader.TLabel", font=("Segoe UI", 11, "bold"))
        style.configure("Action.TButton", font=("Segoe UI", 10, "bold"), padding=8)
        style.configure("Treeview", rowheight=25)
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"))

    def _build_interface(self):
        header = ttk.Frame(self, padding=(18, 14))
        header.pack(fill="x")
        ttk.Label(header, text="Hálózati behatolásészlelő rendszer", style="Header.TLabel").pack(anchor="w")
        ttk.Label(
            header,
            text="Forgalom osztályozása, modellek tanítása és eredmények megtekintése",
        ).pack(anchor="w", pady=(3, 0))

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill="both", expand=True, padx=14, pady=(0, 12))
        self.detection_tab = ttk.Frame(self.notebook, padding=12)
        self.learning_tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(self.detection_tab, text="  Észlelés  ")
        self.notebook.add(self.learning_tab, text="  Tanulás  ")

        self._build_detection_tab()
        self._build_learning_tab()

        self.status_var = tk.StringVar(value="Készen áll.")
        ttk.Label(self, textvariable=self.status_var, relief="sunken", anchor="w", padding=5).pack(fill="x", side="bottom")

    
    def _build_detection_tab(self):
        tab = self.detection_tab

        config = ttk.LabelFrame(tab, text="Észlelési beállítások", padding=10)
        config.pack(fill="x")

        self.csv_var = tk.StringVar(value=str(BASE_DIR / "captured_traffic" / "live_capture_20261216_200539.csv"))

        # CSV kiválasztása
        self._file_row(config, 0, "Forgalmi CSV:", self.csv_var, self._browse_csv)

        # Modellek kiválasztása
        ttk.Label(config, text="Használandó modellek:").grid(row=1, column=0, sticky="nw", pady=6)

        choices = ttk.Frame(config)
        choices.grid(row=1, column=1, sticky="w", pady=6)

        self.detection_model_vars = {
            "naive_bayes": tk.BooleanVar(value=False),
            "decision_tree": tk.BooleanVar(value=False),
            "random_forest": tk.BooleanVar(value=True),
        }

        model_labels = {
            "naive_bayes": "Naive Bayes",
            "decision_tree": "Decision Tree",
            "random_forest": "Random Forest",
        }

        for name, variable in self.detection_model_vars.items():
            ttk.Checkbutton(choices, text=model_labels[name], variable=variable).pack(side="left", padx=(0, 12))

        # Összes modell kiválasztása
        ttk.Button(choices, text="Összes kiválasztása",
                   command=lambda: 
                   [variable.set(True)
                    for variable in self.detection_model_vars.values()]).pack(side="left", padx=5)

        # Összes modell kijelölésének törlése
        ttk.Button(choices, text="Kijelölés törlése",
            command=lambda: [
                variable.set(False)
                for variable in self.detection_model_vars.values()]).pack(side="left", padx=5)

        ttk.Button(config, text="Észlelés indítása", style="Action.TButton", command=self.start_detection
                    ).grid(row=2, column=1, sticky="w", pady=8)

        # Összesítés
        summary = ttk.LabelFrame(
            tab, text="Észlelési összesítés", padding=9
        )
        summary.pack(fill="x", pady=(10, 8))

        self.det_summary = tk.StringVar(
            value="Még nem történt osztályozás."
        )
        ttk.Label(summary, textvariable=self.det_summary).pack(anchor="w")

        # Eredménytábla
        results_frame = ttk.LabelFrame(
            tab, text="Észlelési eredmények", padding=8
        )
        results_frame.pack(fill="both", expand=True)

        toolbar = ttk.Frame(results_frame)
        toolbar.pack(fill="x", pady=(0, 6))

        self.show_all_var = tk.BooleanVar(value=True)

        checkbutton = ttk.Checkbutton(toolbar, text="Teljes forgalom megjelenítése", variable=self.show_all_var, command=self._refresh_detection_table)
        checkbutton.pack(side="left")

        ttk.Label(toolbar, text="Megjelenített modell:").pack(
            side="left", padx=(15, 5)
        )

        self.result_model_box = ttk.Combobox(
            toolbar,
            textvariable=self.selected_detection_model,
            state="readonly",
            width=18
        )
        self.result_model_box.pack(side="left")
        self.result_model_box.bind(
            "<<ComboboxSelected>>",
            lambda event: self._refresh_detection_table()
        )

        ttk.Button(
            toolbar,
            text="Eredmények mentése másként...",
            command=self._save_detection_results
        ).pack(side="right")

        table_wrap = ttk.Frame(results_frame)
        table_wrap.pack(fill="both", expand=True)

        self.det_tree = ttk.Treeview(
            table_wrap, show="headings"
        )

        yscroll = ttk.Scrollbar(
            table_wrap, orient="vertical",
            command=self.det_tree.yview
        )

        xscroll = ttk.Scrollbar(
            table_wrap, orient="horizontal",
            command=self.det_tree.xview
        )

        self.det_tree.configure(
            yscrollcommand=yscroll.set,
            xscrollcommand=xscroll.set
        )

        self.det_tree.grid(row=0, column=0, sticky="nsew")
        yscroll.grid(row=0, column=1, sticky="ns")
        xscroll.grid(row=1, column=0, sticky="ew")

        table_wrap.rowconfigure(0, weight=1)
        table_wrap.columnconfigure(0, weight=1)


    def _build_learning_tab(self):
        tab = self.learning_tab
        config = ttk.LabelFrame(tab, text="Tanítási beállítások", padding=10)
        config.pack(fill="x")

        self.dataset_var = tk.StringVar(value=str(BASE_DIR / "Bemeneti-adathalmaz"))
        self._file_row(config, 0, "Adathalmaz mappa:", self.dataset_var, self._browse_dataset, directory=True)

        ttk.Label(config, text="Tanítandó modellek:").grid(row=1, column=0, sticky="nw", pady=6)
        choices = ttk.Frame(config)
        choices.grid(row=1, column=1, sticky="w", pady=6)
        self.learn_vars = {
            "Naive Bayes": tk.BooleanVar(value=True),
            "Decision Tree": tk.BooleanVar(value=True),
            "Random Forest": tk.BooleanVar(value=True),
        }
        for name, variable in self.learn_vars.items():
            ttk.Checkbutton(choices, text=name, variable=variable).pack(side="left", padx=(0, 14))

        ttk.Button(config, text="Tanítás indítása", style="Action.TButton",
                   command=self.start_learning).grid(row=1, column=2, padx=(12, 0), sticky="w")

        content = ttk.Panedwindow(tab, orient="horizontal")
        content.pack(fill="both", expand=True, pady=(10, 0))

        left = ttk.Frame(content, padding=(0, 0, 6, 0))
        right = ttk.Frame(content, padding=(6, 0, 0, 0))
        content.add(left, weight=3)
        content.add(right, weight=2)

        ttk.Label(left, text="Szöveges napló", style="Subheader.TLabel").pack(anchor="w")
        log_wrap = ttk.Frame(left)
        log_wrap.pack(fill="both", expand=True, pady=(5, 0))
        self.log_text = tk.Text(log_wrap, wrap="word", height=18, state="disabled",
                                font=("Consolas", 9), background="#101820", foreground="#e7edf2")
        log_scroll = ttk.Scrollbar(log_wrap, command=self.log_text.yview)
        self.log_text.configure(yscrollcommand=log_scroll.set)
        self.log_text.pack(side="left", fill="both", expand=True)
        log_scroll.pack(side="right", fill="y")

        ttk.Label(right, text="Generált ábrák", style="Subheader.TLabel").pack(anchor="w")
        self.image_list = tk.Listbox(right, height=7, exportselection=False)
        self.image_list.pack(fill="x", pady=(5, 6))
        self.image_list.bind("<<ListboxSelect>>", self._show_selected_image)
        self.image_preview = ttk.Label(right, text="A tanítás után itt jelennek meg az ábrák.",
                                       anchor="center", justify="center")
        self.image_preview.pack(fill="both", expand=True)

    def _file_row(self, parent, row, label, variable, browse_command, directory=False):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 8), pady=5)
        entry = ttk.Entry(parent, textvariable=variable)
        entry.grid(row=row, column=1, sticky="ew", pady=5)
        ttk.Button(parent, text="Tallózás…", command=browse_command).grid(row=row, column=2, padx=(8, 0), pady=5)
        parent.columnconfigure(1, weight=1)

    def _browse_csv(self):
        path = filedialog.askopenfilename(
            title="Forgalmi CSV kiválasztása",
            filetypes=(("CSV fájlok", "*.csv"), ("Minden fájl", "*.*")),
        )
        if path:
            self.csv_var.set(path)

    def _browse_model(self):
        path = filedialog.askopenfilename(
            title="Tanított modell kiválasztása",
            filetypes=(("Joblib modellek", "*.joblib"), ("Minden fájl", "*.*")),
        )
        if path:
            self.model_var.set(path)

    def _browse_dataset(self):
        path = filedialog.askdirectory(title="Tanítási adathalmaz mappája")
        if path:
            self.dataset_var.set(path)

    def _set_busy(self, busy, message=None):
        self.busy = busy
        if message:
            self.status_var.set(message)

    def _run_background(self, task, description):
        if self.busy:
            messagebox.showwarning("Folyamatban", "Már fut egy művelet. Várd meg a befejezését.")
            return
        self._set_busy(True, description)
        self.events.put(("log", f"\n{'=' * 68}\n{description}\n"))
        thread = threading.Thread(target=self._worker, args=(task,), daemon=True)
        thread.start()

    def _worker(self, task):
        import contextlib
        import sys
        writer = QueueWriter(self.events)
        try:
            with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
                result = task()
            self.events.put(("success", result))
        except Exception:
            self.events.put(("error", traceback.format_exc()))
        finally:
            self.events.put(("finished", None))

    
    def start_detection(self):
        csv_path = Path(self.csv_var.get()).expanduser()

        if not csv_path.is_file():
            messagebox.showerror(
                "Hiányzó CSV",
                f"A CSV fájl nem található:\n{csv_path}"
            )
            return

        selected_models = [
            name for name, variable in self.detection_model_vars.items()
            if variable.get()
        ]

        if not selected_models:
            messagebox.showwarning(
                "Nincs modell kiválasztva",
                "Válassz ki legalább egy modellt!"
            )
            return

        model_dir = BASE_DIR / "tanulas_eredmenyek"

        model_paths = {
            name: model_dir / f"{name}.joblib"
            for name in selected_models
        }

        missing = [
            str(path) for path in model_paths.values()
            if not path.is_file()
        ]

        if missing:
            messagebox.showerror(
                "Hiányzó modell",
                "A következő modellfájlok nem találhatók:\n\n"
                + "\n".join(missing)
            )
            return

        def task():
            detector = load_module(
                "ids_detection_module",
                DETECTION_SCRIPT
            )

            # A CSV-t csak egyszer töltjük be.
            df = detector.load_traffic(csv_path)

            results = {}
            failed = []

            for name, model_path in model_paths.items():
                try:
                    print(f"\n{'=' * 50}")
                    print(f"{name} modell futtatása...")

                    result = detector.predict_traffic(
                        name,
                        model_path,
                        df,
                        csv_path
                    )

                    results[name] = result

                    attacks = (
                        result["Predicted_Label"] == "ATTACK"
                    ).sum()

                    benign = (
                        result["Predicted_Label"] == "BENIGN"
                    ).sum()

                    print(f"Normál forgalom: {benign:,}")
                    print(f"Támadások: {attacks:,}")

                except Exception as error:
                    failed.append((name, str(error)))
                    print(f"HIBA ({name}): {error}")

            if not results:
                raise RuntimeError(
                    "Egyetlen modell sem tudta elvégezni az észlelést."
                )

            self.events.put(
                ("detection_result", (results, failed))
            )

            return (
                f"Észlelés befejezve. "
                f"Sikeres modellek: {len(results)}. "
                f"Sikertelen modellek: {len(failed)}."
            )

        self._run_background(task, "Észlelés indítása...")


    def start_learning(self):
        dataset = Path(self.dataset_var.get()).expanduser()
        selected = [name for name, var in self.learn_vars.items() if var.get()]
        if not dataset.is_dir():
            messagebox.showerror("Hiányzó adathalmaz", f"A mappa nem található:\n{dataset}")
            return
        if not selected:
            messagebox.showwarning("Nincs modell", "Válassz ki legalább egy tanítandó modellt.")
            return

        def task():
            trainer = load_module("ids_learning_module", LEARNING_SCRIPT)
            trainer.DATASET_DIR = dataset
            X, y = trainer.load_dataset(dataset)
            X_train, X_test, y_train, y_test = trainer.split_dataset(X, y)
            print(f"\nTanító minták alulmintavételezés előtt: {len(X_train):,}")
            print(f"Tesztminták: {len(X_test):,}")
            X_train, y_train = trainer.undersample(X_train, y_train)
            print("\nTanító adatok alulmintavételezés után:")
            print(f"Tanító minták: {len(X_train):,}")
            print(f"Tesztminták: {len(X_test):,}")
            print(f"Normál tanító minták: {(y_train == 0).sum():,}")
            print(f"Támadó tanító minták: {(y_train == 1).sum():,}")

            all_models = trainer.create_models()
            chosen_models = {name: all_models[name] for name in selected}
            results, trained = trainer.train_and_evaluate(
                chosen_models, X_train, X_test, y_train, y_test
            )
            trainer.compare_models(results)
            trainer.save_models(trained)
            print("\nA kiválasztott modellek tanítása és értékelése befejeződött.")
            self.events.put(("learning_result", (results, trainer.PICTURE_OUTPUT_DIR)))
            return results.to_string(index=False)
        self._run_background(task, "Modelltanítás indítása…")

    def _process_events(self):
        try:
            while True:
                event, payload = self.events.get_nowait()
                if event == "log":
                    self._append_log(payload)
                elif event == "detection_result":
                    results, failed = payload

                    self.detection_results = results

                    model_names = list(results.keys())

                    self.result_model_box["values"] = model_names

                    self.selected_detection_model.set(model_names[0])

                    summary_parts = []

                    for name, result in results.items():
                        attacks = (
                            result["Predicted_Label"] == "ATTACK"
                        ).sum()

                        benign = (
                            result["Predicted_Label"] == "BENIGN"
                        ).sum()

                        rate = attacks / len(result) * 100

                        summary_parts.append(
                            f"{name}: {attacks:,} támadás, "
                            f"{benign:,} normál ({rate:.2f}%)"
                        )

                    summary = " | ".join(summary_parts)

                    if failed:
                        summary += " | Hibák: " + ", ".join(
                            name for name, error in failed
                        )

                    self.det_summary.set(summary)

                    self._refresh_detection_table()
                elif event == "learning_result":
                    _, image_dir = payload
                    self._load_learning_images(Path(image_dir))
                elif event == "success":
                    self.status_var.set(str(payload))
                elif event == "error":
                    self._append_log("\nHIBA:\n" + payload)
                    self.status_var.set("A művelet hibával leállt.")
                    messagebox.showerror("Futtatási hiba", payload[-3500:])
                elif event == "finished":
                    self._set_busy(False)
        except queue.Empty:
            pass
        self.after(100, self._process_events)

    def _append_log(self, text):
        self.log_text.configure(state="normal")
        self.log_text.insert("end", text)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")

    
    def _refresh_detection_table(self):
        for item in self.det_tree.get_children():
            self.det_tree.delete(item)

        model_name = self.selected_detection_model.get()

        if not model_name or model_name not in self.detection_results:
            return

        df = self.detection_results[model_name]

        if not self.show_all_var.get():
            df = df[df["Predicted_Label"] == "ATTACK"]

        columns = list(df.columns)

        result_columns = [
            c for c in ("Predicted_Label", "Attack_Probability")
            if c in columns
        ]

        original = [
            c for c in columns
            if c not in result_columns
        ]

        display_columns = original[:12] + result_columns

        self.det_tree["columns"] = display_columns

        for column in display_columns:
            self.det_tree.heading(column, text=column)
            self.det_tree.column(
                column, width=125, minwidth=80, stretch=True
            )

        self.det_tree.tag_configure(
            "attack", background="#ffe4e4"
        )

        self.det_tree.tag_configure(
            "benign", background="#e8f5e9"
        )

        for _, row in df.iterrows():
            values = []

            for column in display_columns:
                value = row[column]

                if column == "Attack_Probability" and pd.notna(value):
                    value = f"{float(value):.4f}"

                values.append(value)

            tag = (
                "attack"
                if row["Predicted_Label"] == "ATTACK"
                else "benign"
            )

            self.det_tree.insert(
                "", "end",
                values=values,
                tags=(tag,)
            )

    
    def _save_detection_results(self):
        model_name = self.selected_detection_model.get()

        if not model_name or model_name not in self.detection_results:
            messagebox.showinfo(
                "Nincs eredmény",
                "Először futtass egy észlelést."
            )
            return

        path = filedialog.asksaveasfilename(
            title="Észlelési eredmények mentése",
            defaultextension=".csv",
            initialfile=f"{model_name}_predictions.csv",
            filetypes=(("CSV fájlok", "*.csv"),)
        )

        if path:
            try:
                self.detection_results[model_name].to_csv(
                    path, index=False
                )

                messagebox.showinfo(
                    "Mentés",
                    f"Az eredmények mentése sikerült:\n{path}"
                )

            except Exception as error:
                messagebox.showerror(
                    "Mentési hiba", str(error)
                )


    def _load_learning_images(self, image_dir):
        self.image_list.delete(0, "end")
        self.learning_images = sorted(image_dir.glob("*.png")) if image_dir.is_dir() else []
        for path in self.learning_images:
            self.image_list.insert("end", path.name)
        if self.learning_images:
            self.image_list.selection_set(0)
            self._show_selected_image()
        else:
            self.image_preview.configure(image="", text=f"Nem található PNG-ábra ebben a mappában:\n{image_dir}")

    def _show_selected_image(self, _event=None):
        selection = self.image_list.curselection()
        if not selection:
            return
        path = self.learning_images[selection[0]]
        try:
            from PIL import Image, ImageTk
            image = Image.open(path)
            image.thumbnail((560, 470))
            photo = ImageTk.PhotoImage(image)
            self._image_refs = [photo]
            self.image_preview.configure(image=photo, text="")
        except ImportError:
            self.image_preview.configure(
                image="", text=f"{path.name}\nA kép megjelenítéséhez telepítsd: pip install pillow"
            )
        except Exception as error:
            self.image_preview.configure(image="", text=f"A kép nem nyitható meg:\n{error}")


if __name__ == "__main__":
    app = IDSApplication()
    app.mainloop()
