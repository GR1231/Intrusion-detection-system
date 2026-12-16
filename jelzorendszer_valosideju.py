#Valosideju forgalomfigyeles fuggveny

from __future__ import annotations

import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Callable, Mapping

from elo_forgalomrogzites import capture_flows
from jelzorendszer_felismeres import format_detection_summary, run_detection

BASE_DIR = Path(__file__).resolve().parent
CAPTURE_DIR = BASE_DIR / "captured_traffic"
MAX_CAPTURE_FILES = 15
EventPublisher = Callable[[tuple[str, object]], None]


def run_realtime_monitor(
    interface: str,
    duration_minutes: int,
    model_paths: Mapping[str, Path],
    stop_event: threading.Event,
    publish: EventPublisher,
    output_dir: Path = CAPTURE_DIR,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    while not stop_event.is_set():
        started_at = datetime.now()
        csv_path = output_dir / (
            f"live_capture_{started_at:%Y%m%d_%H%M%S_%f}.csv"
        )
        publish((
            "rt_status",
            f"Gyűjtés folyamatban | {interface} | "
            f"indítás: {started_at:%Y-%m-%d %H:%M:%S}",
        ))
        publish(("rt_log", f"\n--- Új gyűjtés: {csv_path.name} ---\n"))

        capture_flows(interface, csv_path, duration_minutes, stop_event)

        if not csv_path.is_file() or csv_path.stat().st_size == 0:
            publish((
                "rt_log",
                f"Üres vagy nem létrejött CSV, értékelés kihagyva: {csv_path.name}\n",
            ))
        else:
            publish((
                "rt_log",
                f"Gyűjtés lezárva: {csv_path.name} "
                f"({csv_path.stat().st_size:,} bájt).\n",
            ))
            try:
                results, failures = run_detection(
                    csv_path,
                    model_paths,
                    log=lambda text: publish(("rt_log", text)),
                )
                summary = format_detection_summary(results, failures)
                publish(("rt_summary", summary))
            except Exception:
                publish((
                    "rt_log",
                    "A CSV értékelése hibával leállt:\n"
                    + traceback.format_exc()
                    + "\n",
                ))

        # Max 15 fajl, a legregebbit torli
        csv_files = sorted(
            output_dir.glob("live_capture_*.csv"),
            key=lambda path: path.stat().st_mtime,
        )
        for old_file in csv_files[:-MAX_CAPTURE_FILES]:
            try:
                old_file.unlink()
                publish(("rt_log", f"Régi CSV törölve: {old_file.name}\n"))
            except OSError as error:
                publish((
                    "rt_log",
                    f"Nem sikerült törölni a régi CSV-t ({old_file.name}): {error}\n",
                ))

        if stop_event.is_set():
            break

    publish(("rt_log", "\nA valós idejű gyűjtés leállt.\n"))
    publish(("rt_status", "Leállítva."))
