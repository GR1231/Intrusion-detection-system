#!/usr/bin/env python3

#Valós idejű hálózati flow-gyűjtő a hieulw/cicflowmeter használatával.

import os
import shutil
import sys
import threading
from datetime import datetime
from pathlib import Path

from cicflowmeter.sniffer import create_sniffer
from scapy.all import get_if_list
from scapy.interfaces import resolve_iface

OUTPUT_DIR = "captured_traffic"

def require_root() -> None:
    #Újraindítja a programot sudo-val, ha még nem rootként fut.
    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        return

    sudo = shutil.which("sudo")
    if sudo is None:
        raise RuntimeError(
            "A program root jogosultságot igényel, de a 'sudo' nem található. "
            "Indítsd rendszergazdaként."
        )

    print("Root jogosultság szükséges. Újraindítás sudo-val...")
    os.execvp(sudo, [sudo, sys.executable, str(Path(__file__).resolve()), *sys.argv[1:]])


def get_interface_state(interface: str) -> str:
    try:
        return "up" if resolve_iface(interface).is_valid() else "down"
    except ValueError:
        return "ismeretlen"


def list_interfaces() -> list[str]:
    #Scapyval lekéri a rendszer hálózati interfészeit.
    interfaces = sorted(get_if_list())

    if not interfaces:
        raise RuntimeError("A Scapy nem talált hálózati interfészt.")

    return interfaces


def choose_interface(interfaces: list[str]) -> str:
    #Scapy interfészeket jelenít meg, és bekéri a választást.
    print("\nElérhető hálózati interfészek:")
    for index, name in enumerate(interfaces, start=1):
        interface = resolve_iface(name)
        display_name = interface.description or interface.name or name
        state = get_interface_state(interface.network_name)
        print(
            f"  {index}. {display_name} ({interface.network_name})  "
            f"(állapot: {state})"
        )

    while True:
        choice = input("\nVálassza ki a figyelni kívánt interfész sorszámát: ").strip()
        try:
            selected_index = int(choice)
        except ValueError:
            print("Egy sorszámot adjon meg a listából.")
            continue

        if 1 <= selected_index <= len(interfaces):
            return resolve_iface(interfaces[selected_index - 1]).network_name

        print(f"Érvénytelen választás. 1 és {len(interfaces)} közötti számot adjon meg.")


def choose_output_file() -> Path:
    #Bekéri a CSV-fájl nevét, alapértelmezett névvel.
    default_name = f"live_capture_{datetime.now():%Y%m%d_%H%M%S}.csv"
    entered = input(
        f"CSV kimeneti fájl neve [{default_name}]: "
    ).strip()

    filename = entered or default_name
    output_path = Path(OUTPUT_DIR + "/" + filename).expanduser()

    if output_path.suffix.lower() != ".csv":
        output_path = output_path.with_suffix(".csv")

    output_path = output_path.resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    return output_path


def choose_capture_duration() -> int:
    while True:
        entered = input("Rögzítés időtartama percben [10]: ").strip()
        if not entered:
            return 10

        try:
            duration_minutes = int(entered)
        except ValueError:
            print("Pozitív egész számot adjon meg.")
            continue

        if duration_minutes > 0:
            return duration_minutes

        print("Az időtartamnak legalább 1 percnek kell lennie.")


def run_capture(interface: str, output_file: Path, duration_minutes: int) -> int:
    #A Python API-t használja, elkerülve a CICFlowMeter CLI hibás mezőparaméter-átadását.
    sniffer, session = create_sniffer(
        input_file=None,
        input_interface=interface,
        output_mode="csv",
        output=str(output_file),
        input_directory=None,
        fields=None,
        verbose=False,
    )

    print("\nValós idejű forgalomgyűjtés elindult.")
    print(f"Interfész : {interface}")
    print(f"CSV fájl  : {output_file}")
    print(
        f"Automatikus leállítás: {duration_minutes} perc múlva. "
        "Korábbi leállítás: Enter vagy Ctrl+C.\n"
    )

    stop_event = threading.Event()
    timer_expired = threading.Event()
    manual_stop = threading.Event()
    interrupted = threading.Event()
    sniffer_started = False
    timer = None

    def stop_after_timer() -> None:
        timer_expired.set()
        stop_event.set()

    def wait_for_manual_stop() -> None:
        try:
            input()
        except EOFError:
            return
        manual_stop.set()
        stop_event.set()

    try:
        sniffer.start()
        sniffer_started = True
        timer = threading.Timer(duration_minutes * 60, stop_after_timer)
        timer.daemon = True
        timer.start()

        stop_input = threading.Thread(target=wait_for_manual_stop, daemon=True)
        stop_input.start()

        while sniffer.running and not stop_event.wait(0.25):
            pass
    except KeyboardInterrupt:
        print("\nLeállítási kérés érkezett.")
        interrupted.set()
    finally:
        stop_event.set()
        if timer is not None:
            timer.cancel()
        try:
            if sniffer_started and sniffer.running:
                sniffer.stop()
            if sniffer_started:
                sniffer.join()
        finally:
            if hasattr(session, "_gc_stop"):
                session._gc_stop.set()
                session._gc_thread.join(timeout=2.0)
            session.flush_flows()

    if timer_expired.is_set():
        print("A beállított idő letelt; a forgalomgyűjtés leállt.")
        return 0

    if manual_stop.is_set():
        print("A forgalomgyűjtés kézzel leállítva.")
    return 130 if manual_stop.is_set() or interrupted.is_set() else 0


def main() -> int:
    try:
        require_root()

        interfaces = list_interfaces()
        interface = choose_interface(interfaces)
        duration_minutes = choose_capture_duration()
        output_file = choose_output_file()

        return_code = run_capture(interface, output_file, duration_minutes)

        if return_code == 0:
            print(f"\nA forgalomgyűjtés befejeződött. CSV: {output_file}")
        elif return_code == 130:
            print(f"\nA forgalomgyűjtés megszakítva. CSV: {output_file}")
        else:
            print(
                f"\nA CICFlowMeter {return_code} hibakóddal állt le. "
                f"A kimeneti fájl helye: {output_file}"
            )

        return return_code

    except (RuntimeError, OSError) as exc:
        print(f"\nHiba: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
