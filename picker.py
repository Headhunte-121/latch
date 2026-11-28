import sys
import os

def pick_folder_gui(initial_dir=""):
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        root.wm_attributes("-topmost", 1)
        folder = filedialog.askdirectory(
            title="Select Workspace Folder",
            initialdir=initial_dir if initial_dir and os.path.exists(initial_dir) else None
        )
        root.destroy()
        return folder if folder else ""
    except Exception as e:
        return ""

if __name__ == "__main__":
    init = sys.argv[1] if len(sys.argv) > 1 else ""
    res = pick_folder_gui(init)
    if res:
        print(res)
