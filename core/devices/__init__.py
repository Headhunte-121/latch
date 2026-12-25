"""
The devices Latch can test on: this computer's browser as a desktop, a phone or a tablet,
and Safari on a connected iPad. They share the browser tools.
"""
import importlib.util
import io
import base64
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, Optional

from core import browser as browsing

DESKTOP, PHONE, TABLET, IPAD = "desktop", "phone", "tablet", "ipad"
DEVICES = (DESKTOP, PHONE, TABLET, IPAD)
BRIDGE = Path(__file__).with_name("ipad_bridge.py")


class IPadLink:
    """The helper process that talks to the iPad. Started when first needed."""

    def __init__(self):
        self.process = None
        self.replies: "queue.Queue[str]" = queue.Queue()
        self.turn = threading.Lock()  # one question at a time: whoever asks if it is ready must not get, or cut off, the answer to another

    def python(self) -> Optional[str]:
        """A Python that has pymobiledevice3: the one named, or this one."""
        named = os.environ.get("LATCH_IPAD_PYTHON")
        if named and os.path.isfile(named):
            return named
        return sys.executable if importlib.util.find_spec("pymobiledevice3") else None

    def ask(self, wait: float = 60, **request) -> str:
        with self.turn:
            return self._ask(wait, request)

    def _ask(self, wait: float, request: Dict[str, Any]) -> str:
        if not self.process or self.process.poll() is not None:
            program = self.python()
            if not program:
                raise browsing.BrowserError(
                    "iPad support needs the pymobiledevice3 package: pip install pymobiledevice3")
            self.replies = queue.Queue()
            self.process = subprocess.Popen(
                [program, "-I", str(BRIDGE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True, encoding="utf-8")
            threading.Thread(target=lambda out, into: [into.put(line) for line in out],
                             args=(self.process.stdout, self.replies), daemon=True).start()
        try:
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            reply = json.loads(self.replies.get(timeout=wait))
        except (OSError, ValueError, queue.Empty) as exc:
            self.stop()
            raise browsing.BrowserError("the iPad did not answer. Is it plugged in and unlocked?") from exc
        if "error" in reply:
            raise browsing.BrowserError(reply["error"])
        return reply["value"]

    def stop(self) -> None:
        if self.process:
            self.process.kill()
            self.process = None


class Devices(browsing.Browser):
    """The browser tools, on whichever device the test is using now."""

    def __init__(self, address: Optional[str] = None):
        super().__init__(address)
        self.device = DESKTOP
        self.ipad = IPadLink()
        self.ipad_url = ""
        self.screen_size = None            # of the iPad, in the units its pages use

    def available(self) -> bool:
        return True if self.device == IPAD else super().available()

    def current_url(self) -> str:
        return self.ipad_url if self.device == IPAD else super().current_url()

    def run(self, session_id: str, name: str, arguments: Dict[str, Any]) -> str:
        if self.device != IPAD:
            return super().run(session_id, name, arguments)
        before = self._signature() if name == browsing.CLICK else None
        said = self._ipad_act(name, arguments)
        self._ipad_settle()
        if name == browsing.CLICK and self._signature() == before:
            time.sleep(4)  # a shop may take a while to answer a tap
            self._ipad_settle()
        if name == browsing.CLICK and self._signature() == before:
            said += (" NOTHING on the page changed, so it did not work. Try another control, "
                     "or deal with what is in the way.")
        page = json.loads(self._eval(f"JSON.stringify({browsing._READ})"))
        self.ipad_url = page["url"]
        try:
            self.screens[session_id] = self._screenshot()
        except browsing.BrowserError:
            self.screens.pop(session_id, None)  # the page can still be read without it
        view = browsing.describe(page, said)
        self.views[session_id] = view
        return view

    def _screenshot(self) -> str:
        data = self.ipad.ask(op="screenshot", wait=120)
        from PIL import Image
        self.screen_size = Image.open(io.BytesIO(base64.b64decode(data))).size
        return data

    def _eval(self, script: str) -> str:
        return self.ipad.ask(op="eval", js=script)

    def _signature(self) -> str:
        try:
            return self._eval(browsing._SIGNATURE)
        except browsing.BrowserError:
            return ""

    def _ipad_settle(self, most: float = 15.0) -> None:
        end, before, still = time.monotonic() + most, None, 0
        time.sleep(0.8)
        while time.monotonic() < end:
            try:
                now = self._eval("document.readyState + '|' + location.href + '|' + "
                                 "performance.getEntriesByType('resource').length + '|' + " + browsing._WORDS)
            except browsing.BrowserError:
                now = None
            still = still + 1 if now and now == before and now.startswith("complete") else 0
            if still >= 3:
                return
            before = now
            time.sleep(0.6)

    def _tap(self, find: str, what: str) -> None:
        """A real touch on the element that the script `find` returns, checked to have hit it."""
        for attempt in (1, 2):
            found = self._eval(f"""(() => {{ const e = {find};
              if (!e || !e.isConnected) return 'gone';
              window.__target = e;
              e.scrollIntoView({{ block: 'center', inline: 'nearest', behavior: 'instant' }});
              return 'ok'; }})()""")
            if found != "ok":
                raise browsing.BrowserError(f"{what} is not on the page now. Use browser_read.")
            time.sleep(0.8)  # Safari's toolbar shrinks after a scroll, which moves the page
            spot = json.loads(self._eval("""(() => { const e = window.__target;
              const r = e.getBoundingClientRect(), x = r.x + r.width / 2, y = r.y + r.height / 2;
              const top = document.elementFromPoint(x, y);
              if (top && !e.contains(top) && !top.contains(e) && !(e.labels && e.labels[0] && e.labels[0].contains(top)))
                return JSON.stringify('covered');
              window.__felt = false;
              const own = [e, ...(e.labels || [])];
              const feel = ev => { if (ev.composedPath().some(n => own.includes(n))) window.__felt = true; };
              for (const kind of ['touchstart', 'pointerdown']) window.addEventListener(kind, feel, { capture: true, once: true });
              return JSON.stringify({ x: x, y: y, w: innerWidth, h: innerHeight }); })()"""))
            if spot == "covered":
                raise browsing.BrowserError(f"{what} is covered by something. Deal with that first.")
            if not self.screen_size:
                self._screenshot()
            width, height = self.screen_size
            # Safari's page sits under its toolbar and fills the rest of the screen.
            self.ipad.ask(op="tap", x=((width - spot["w"]) / 2 + spot["x"]) / width,
                          y=(height - spot["h"] + spot["y"]) / height)
            time.sleep(0.4)
            try:
                if self._eval("String(window.__felt)") != "false":
                    return  # felt it, or the tap already left the page
            except browsing.BrowserError:
                return
        raise browsing.BrowserError(f"two taps missed {what}. It is not done.")

    def _ipad_act(self, name: str, arguments: Dict[str, Any]) -> str:
        if name == browsing.OPEN:
            self.ipad.ask(op="go", url=arguments["url"], wait=120)  # the first time a window is opened
            return f"Opened {arguments['url']}."
        if name == browsing.READ:
            return "The page as it is now."
        if name == browsing.SCROLL:
            up = arguments.get("direction") == "up"
            self.ipad.ask(op="swipe", x1=0.6, y1=0.35 if up else 0.75, x2=0.6, y2=0.75 if up else 0.35)
            return "Scrolled."
        number = int(arguments["number"])
        control, what = f"window.__latch && window.__latch[{number}]", f"control {number}"
        if name == browsing.CLICK:
            self._tap(control, what)
            return f"Tapped {what}."
        if name == browsing.TYPE:
            text = str(arguments["text"])
            self._tap(control, what)
            time.sleep(0.5)
            self.ipad.ask(op="type", text=text)
            time.sleep(0.5)
            holds = self._eval(f"String(({control}).value)")
            if holds != text:
                raise browsing.BrowserError(f"{what} holds {holds[:60]!r}, not the text. It is not done.")
            return f"Typed into {what}."
        return self._ipad_choose(control, what, str(arguments["option"]))

    def _ipad_choose(self, control: str, what: str, option: str) -> str:
        wanted = json.dumps(option)
        shows = (f"(() => {{ const s = {control}; const v = s.value || s.getAttribute('value');"
                 " const o = [...s.querySelectorAll('option')].find(o => o.value === String(v));"
                 " return o ? o.text.trim() : String(v); })()")
        native = self._eval(f"""(() => {{ const s = {control};
          if (!s || s.tagName !== 'SELECT') return 'custom';
          const o = [...s.options].find(o => o.text.trim() === {wanted}) || [...s.options].find(o => o.text.includes({wanted}));
          if (!o) return 'none';
          s.value = o.value;
          s.dispatchEvent(new Event('input', {{ bubbles: true }}));
          s.dispatchEvent(new Event('change', {{ bubbles: true }}));
          return 'set'; }})()""")
        if native == "custom":  # a list the page draws itself: open it and touch the line
            self._tap(control, what)
            time.sleep(1.0)
            self._tap(f"""(() => {{ const found = [];
              const walk = root => {{ for (const e of root.querySelectorAll('*')) {{
                if (e.shadowRoot) walk(e.shadowRoot);
                if (e.tagName !== 'OPTION' && !e.children.length && e.textContent.trim() === {wanted}
                    && e.getBoundingClientRect().width && /option|item/i.test(e.className + e.getAttribute('role'))) found.push(e); }} }};
              walk(document); return found[0]; }})()""", f"the line {option}")
            self._ipad_settle()
        chosen = self._eval(shows)
        if option not in chosen:
            raise browsing.BrowserError(f"{what} shows {chosen!r}, not {option}. It is not done.")
        return f"Chose {option}; {what} shows it now."
