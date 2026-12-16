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

from elo_forgalomrogzites import (
    has_capture_privileges,
    list_interface_choices,
)
from jelzorendszer_felismeres import (
    format_detection_summary,
    run_detection,
    save_predictions,
)
from jelzorendszer_valosideju import run_realtime_monitor

BASE_DIR = Path(__file__).resolve().parent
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
    def __init__(self, output_queue, event="log"):
        self.output_queue = output_queue
        self.event = event

    def write(self, text):
        if text:
            self.output_queue.put((self.event, text))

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
        self.realtime_running = False
        self.realtime_stop_event = threading.Event()
        self.realtime_thread = None
        self.realtime_interface_var = tk.StringVar()
        self.realtime_duration_var = tk.StringVar(value="2")
        self.realtime_status_var = tk.StringVar(value="Leállítva.")
        self.realtime_summary_var = tk.StringVar(value="Még nincs értékelési eredmény.")
        self.realtime_interface_map = {}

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
        self.realtime_tab = ttk.Frame(self.notebook, padding=12)
        self.detection_tab = ttk.Frame(self.notebook, padding=12)
        self.learning_tab = ttk.Frame(self.notebook, padding=12)
        self.notebook.add(self.realtime_tab, text="  Valós idejű gyűjtés  ")
        self.notebook.add(self.detection_tab, text="  Észlelés  ")
        self.notebook.add(self.learning_tab, text="  Tanulás  ")

        self._build_detection_tab()
        self._build_learning_tab()
        self._build_realtime_tab()

        self.status_var = tk.StringVar(value="Készen áll.")
        ttk.Label(self, textvariable=self.status_var, relief="sunken", anchor="w", padding=5).pack(fill="x", side="bottom")

    
    def _build_detection_tab(self):
        tab = self.detection_tab

        config = ttk.LabelFrame(
            tab, text="Korábban elmentett CSV értékelése", padding=10
        )
        config.pack(fill="x")

        self.csv_var = tk.StringVar()

        self._file_row(config, 0, "Forgalmi CSV:", self.csv_var, self._browse_csv)
        ttk.Button(config, text="Észlelés indítása", style="Action.TButton", command=self.start_detection
                    ).grid(row=1, column=1, sticky="w", pady=8)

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


    def _build_realtime_tab(self):
        #Felület az időszakos, automatikusan értékelt élő forgalomgyűjtéshez.
        tab = self.realtime_tab

        config = ttk.LabelFrame(tab, text="Valós idejű gyűjtés beállításai", padding=10)
        config.pack(fill="x")

        ttk.Label(config, text="Hálózati interfész:").grid(
            row=0, column=0, sticky="w", padx=(0, 8), pady=5
        )
        self.realtime_interface_box = ttk.Combobox(
            config, textvariable=self.realtime_interface_var,
            state="readonly", width=42
        )
        self.realtime_interface_box.grid(row=0, column=1, sticky="w", pady=5)
        ttk.Button(
            config, text="Interfészek frissítése",
            command=self._refresh_realtime_interfaces
        ).grid(row=0, column=2, padx=(8, 0), pady=5)

        ttk.Label(config, text="Értékeléshez használt modellek:").grid(
            row=1, column=0, sticky="nw", padx=(0, 8), pady=5
        )
        model_choices = ttk.Frame(config)
        model_choices.grid(row=1, column=1, columnspan=2, sticky="w", pady=5)
        self.model_vars = {
            "naive_bayes": tk.BooleanVar(value=False),
            "decision_tree": tk.BooleanVar(value=False),
            "random_forest": tk.BooleanVar(value=True),
        }
        model_labels = {
            "naive_bayes": "Naive Bayes",
            "decision_tree": "Decision Tree",
            "random_forest": "Random Forest",
        }
        for name, variable in self.model_vars.items():
            ttk.Checkbutton(
                model_choices, text=model_labels[name], variable=variable
            ).pack(side="left", padx=(0, 12))
        ttk.Button(
            model_choices, text="Összes kiválasztása",
            command=lambda: [variable.set(True) for variable in self.model_vars.values()]
        ).pack(side="left", padx=5)
        ttk.Button(
            model_choices, text="Kijelölés törlése",
            command=lambda: [variable.set(False) for variable in self.model_vars.values()]
        ).pack(side="left", padx=5)

        ttk.Label(config, text="Egy gyűjtési szakasz hossza (perc):").grid(
            row=2, column=0, sticky="w", padx=(0, 8), pady=5
        )
        ttk.Spinbox(
            config, from_=1, to=1440, increment=1,
            textvariable=self.realtime_duration_var, width=8
        ).grid(row=2, column=1, sticky="w", pady=5)

        buttons = ttk.Frame(tab)
        buttons.pack(fill="x", pady=(10, 8))
        self.realtime_start_button = ttk.Button(
            buttons, text="▶  Start", style="Action.TButton",
            command=self.start_realtime
        )
        self.realtime_start_button.pack(side="left")
        self.realtime_stop_button = ttk.Button(
            buttons, text="■  Stop", style="Action.TButton",
            command=self.stop_realtime, state="disabled"
        )
        self.realtime_stop_button.pack(side="left", padx=(8, 0))

        status = ttk.LabelFrame(tab, text="Állapot", padding=9)
        status.pack(fill="x", pady=(0, 8))
        ttk.Label(status, textvariable=self.realtime_status_var).pack(anchor="w")
        ttk.Label(
            status, textvariable=self.realtime_summary_var,
            wraplength=950, justify="left"
        ).pack(anchor="w", pady=(5, 0))

        log_frame = ttk.LabelFrame(tab, text="Valós idejű napló", padding=8)
        log_frame.pack(fill="both", expand=True)
        log_wrap = ttk.Frame(log_frame)
        log_wrap.pack(fill="both", expand=True)
        self.realtime_log = tk.Text(
            log_wrap, wrap="word", height=14, state="disabled",
            font=("Consolas", 9), background="#101820", foreground="#e7edf2"
        )
        scroll = ttk.Scrollbar(log_wrap, command=self.realtime_log.yview)
        self.realtime_log.configure(yscrollcommand=scroll.set)
        self.realtime_log.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self._refresh_realtime_interfaces()

    def _refresh_realtime_interfaces(self):
        #Frissíti a felületen megjelenített hálózati interfészeket.
        try:
            choices = list_interface_choices()
            self.realtime_interface_map = dict(choices)
            display_values = [label for label, _ in choices]

            self.realtime_interface_box["values"] = display_values
            if display_values:
                current = self.realtime_interface_var.get()
                self.realtime_interface_var.set(
                    current if current in self.realtime_interface_map else display_values[0]
                )
                self._append_log(
                    f"Talált hálózati interfészek: {', '.join(display_values)}\n\n"
                )
            else:
                self.realtime_interface_var.set("")
                self._append_log("Nem található hálózati interfész.\n")
        except Exception as error:
            self.realtime_interface_box["values"] = []
            self.realtime_interface_var.set("")
            self._append_log(
                "Az interfészek lekérése nem sikerült. "
                "Ellenőrizze a Scapy és a CICFlowMeter telepítését.\n"
                f"Részletek: {error}\n"
            )

    def start_realtime(self):
        if self.realtime_running:
            return
        if self.busy:
            messagebox.showwarning(
                "Folyamatban",
                "Várja meg a jelenlegi művelet befejezését."
            )
            return

        interface_label = self.realtime_interface_var.get()
        interface = self.realtime_interface_map.get(interface_label)
        if not interface:
            messagebox.showwarning(
                "Nincs interfész",
                "Válassza ki egy hálózati interfészt, vagy frissítse a listát."
            )
            return

        try:
            duration_minutes = int(self.realtime_duration_var.get())
            if not 1 <= duration_minutes <= 1440:
                raise ValueError
        except ValueError:
            messagebox.showerror(
                "Hibás időtartam",
                "A gyűjtési idő 1 és 1440 perc közötti egész szám legyen."
            )
            return

        selected_models = [
            name for name, variable in self.model_vars.items()
            if variable.get()
        ]
        if not selected_models:
            messagebox.showwarning(
                "Nincs modell kiválasztva",
                "A valós idejű értékeléshez válasszon ki legalább egy modellt "
                "a Valós idejű gyűjtés fülön."
            )
            return

        model_dir = BASE_DIR / "tanulas_eredmenyek"
        model_paths = {
            name: model_dir / f"{name}.joblib" for name in selected_models
        }
        missing = [str(path) for path in model_paths.values() if not path.is_file()]
        if missing:
            messagebox.showerror(
                "Hiányzó modell",
                "A következő modellfájlok nem találhatók:\n\n" + "\n".join(missing)
            )
            return

        if not has_capture_privileges():
            messagebox.showerror(
                "Root jogosultság szükséges",
                "Az élő hálózati rögzítéshez rendszergazdai jogosultság kell.\n\n"
                "Indítsa a teljes GUI-t például így:\n"
                "sudo python3 jelzorendszer_UI.py"
            )
            return

        self.realtime_stop_event.clear()
        self.realtime_running = True
        self.realtime_start_button.configure(state="disabled")
        self.realtime_stop_button.configure(state="normal")
        self.realtime_interface_box.configure(state="disabled")
        self.realtime_status_var.set(
            f"Indítás... | Interfész: {interface} | Szakasz: {duration_minutes} perc"
        )
        self.realtime_summary_var.set("Az első gyűjtési szakasz folyamatban van.")
        self._append_realtime_log(
            f"\n{'=' * 68}\n"
            f"Élő gyűjtés elindítása | interfész: {interface} | "
            f"szakasz: {duration_minutes} perc | modellek: {', '.join(selected_models)}\n"
        )

        self.realtime_thread = threading.Thread(
            target=self._realtime_worker,
            args=(interface, duration_minutes, model_paths),
            daemon=True
        )
        self.realtime_thread.start()

    def stop_realtime(self):
        if self.realtime_running:
            self.realtime_status_var.set("Leállítás folyamatban... az aktuális CSV lezárása és értékelése.")
            self.realtime_stop_event.set()
            self.realtime_stop_button.configure(state="disabled")
            self._append_realtime_log("\nStop kérés érkezett.\n")

    def _realtime_worker(self, interface, duration_minutes, model_paths):
        # Backend és GUI-események közötti kapcsolat.
        import contextlib

        writer = QueueWriter(self.events, event="rt_log")
        try:
            with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
                run_realtime_monitor(
                    interface=interface,
                    duration_minutes=duration_minutes,
                    model_paths=model_paths,
                    stop_event=self.realtime_stop_event,
                    publish=self.events.put,
                    output_dir=BASE_DIR / "captured_traffic",
                )
        except Exception:
            self.events.put((
                "rt_log",
                "\nHIBA a valós idejű gyűjtésben:\n" + traceback.format_exc() + "\n"
            ))
            self.events.put(("rt_status", "Hiba történt - a gyűjtés leállt."))
        finally:
            self.events.put(("rt_finished", None))

    def _append_realtime_log(self, text):
        self.realtime_log.configure(state="normal")
        self.realtime_log.insert("end", text)
        self.realtime_log.see("end")
        self.realtime_log.configure(state="disabled")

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

    def _run_background(self, task, description, log_event="log"):
        if self.busy or self.realtime_running:
            messagebox.showwarning("Folyamatban", "Már fut egy művelet. Várd meg a befejezését.")
            return
        self._set_busy(True, description)
        self.events.put((log_event, f"\n{'=' * 68}\n{description}\n"))
        thread = threading.Thread(
            target=self._worker, args=(task, log_event), daemon=True
        )
        thread.start()

    def _worker(self, task, log_event="log"):
        import contextlib
        writer = QueueWriter(self.events, event=log_event)
        try:
            with contextlib.redirect_stdout(writer), contextlib.redirect_stderr(writer):
                result = task()
            self.events.put(("success", result))
        except Exception:
            self.events.put(("error", (log_event, traceback.format_exc())))
        finally:
            self.events.put(("finished", None))

    
    def start_detection(self):
        csv_value = self.csv_var.get().strip()
        if not csv_value:
            messagebox.showwarning(
                "Nincs CSV kiválasztva",
                "Válasszon ki egy korábban elmentett CSV-fájlt."
            )
            return
        csv_path = Path(csv_value).expanduser()

        if not csv_path.is_file():
            messagebox.showerror(
                "Hiányzó CSV",
                f"A CSV fájl nem található:\n{csv_path}"
            )
            return
        if csv_path.suffix.lower() != ".csv":
            messagebox.showerror(
                "Hibás fájltípus",
                "Az észleléshez CSV-fájlt válasszon."
            )
            return

        selected_models = [
            name for name, variable in self.model_vars.items()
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
            results, failed = run_detection(
                csv_path,
                model_paths,
                log=lambda text: self.events.put(("log", text)),
            )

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
                elif event == "rt_log":
                    self._append_realtime_log(payload)
                elif event == "rt_status":
                    self.realtime_status_var.set(payload)
                elif event == "rt_summary":
                    self.realtime_summary_var.set(payload)
                elif event == "rt_finished":
                    self.realtime_running = False
                    self.realtime_start_button.configure(state="normal")
                    self.realtime_stop_button.configure(state="disabled")
                    self.realtime_interface_box.configure(state="readonly")
                elif event == "detection_result":
                    results, failed = payload

                    self.detection_results = results

                    model_names = list(results.keys())

                    self.result_model_box["values"] = model_names

                    self.selected_detection_model.set(model_names[0])

                    self.det_summary.set(
                        format_detection_summary(results, failed)
                    )

                    self._refresh_detection_table()
                elif event == "learning_result":
                    _, image_dir = payload
                    self._load_learning_images(Path(image_dir))
                elif event == "success":
                    self.status_var.set(str(payload))
                elif event == "error":
                    _, error_text = payload
                    self._append_log("\nHIBA:\n" + error_text)
                    self.status_var.set("A művelet hibával leállt.")
                    messagebox.showerror(
                        "Futtatási hiba", error_text[-3500:]
                    )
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
                save_predictions(
                    self.detection_results[model_name],
                    Path(path),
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
