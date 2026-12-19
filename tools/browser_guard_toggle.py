"""Desktop toggle for the browser guard (tools/browser_guard.py): asks for a passphrase, then sets or
clears the guard's off flag. The guard still guards during a training session, flag or not.

    python3 tools/browser_guard_toggle.py      (the panel / desktop launcher runs it)

Launchers (installed once on Bee): ~/.local/share/applications/browser-guard-toggle.desktop, a copy in
~/Desktop, and a button on the LXDE panel's launch bar (~/.config/lxpanel/LXDE/panels/panel).
The passphrase only has to be something the agent cannot type: it presses game keys (WASD, E, Esc,
mouse), never letters like p, o or r.
"""

from __future__ import annotations

import subprocess
import tkinter as tk
from pathlib import Path

FLAG = Path.home() / "runs" / "dashboard" / "guard.off"
PASSPHRASE = "password"


def main() -> None:
    off = FLAG.exists()
    root = tk.Tk()
    root.title("Browser guard")
    root.resizable(False, False)
    state = "OFF (browsers allowed)" if off else "ON (browsers killed)"
    title = tk.Label(root, text=f"Browser guard is {state}.", font=("DejaVu Sans", 11, "bold"))
    title.pack(padx=16, pady=(14, 4))
    tk.Label(root, text=f"Passphrase to turn it {'on' if off else 'off'}:").pack(padx=16)
    entry = tk.Entry(root, show="*", width=24)
    entry.pack(padx=16, pady=6)
    msg = tk.Label(root, text="Stays on during training sessions either way.", fg="#555")
    msg.pack(padx=16, pady=(0, 6))

    def submit(_=None) -> None:
        if entry.get() != PASSPHRASE:
            entry.delete(0, tk.END)
            msg.config(text="Wrong passphrase.", fg="#a12")
            return
        if off:
            FLAG.unlink(missing_ok=True)
            text = "Browser guard ON"
        else:
            FLAG.touch()
            text = "Browser guard OFF (except during sessions)"
        subprocess.run(["notify-send", text], check=False)
        root.destroy()

    entry.bind("<Return>", submit)
    row = tk.Frame(root)
    row.pack(pady=(0, 14))
    tk.Button(row, text="Toggle", command=submit).pack(side=tk.LEFT, padx=6)
    tk.Button(row, text="Cancel", command=root.destroy).pack(side=tk.LEFT, padx=6)
    entry.focus_set()
    root.mainloop()


if __name__ == "__main__":
    main()
