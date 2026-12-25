"""
Latch's iPad control, through the iPad's Developer Mode: screenshots, real touches, a
virtual keyboard and, for Safari pages, Web Inspector. It runs as a helper process under a
Python that has pymobiledevice3, and keeps one connection open.

One JSON request per line on stdin, one JSON reply per line on stdout. Screen positions are
fractions of the upright screen, from 0 to 1.
"""
import asyncio
import base64
import io
import json
import math
import os
import sys
import tempfile
import time

from PIL import Image
from pymobiledevice3.lockdown import create_using_usbmux
from pymobiledevice3.remote.core_device.app_service import AppServiceService
from pymobiledevice3.remote.core_device.device_info import DeviceInfoService
from pymobiledevice3.remote.core_device.hid_service import (DIGITIZER_EVENT_END, DIGITIZER_EVENT_POSITION, DIGITIZER_EVENT_START,
                                                            IndigoHIDService, UniversalHIDServiceService)
from pymobiledevice3.remote.core_device.pasteboard_service import (GENERAL_PASTEBOARD,
                                                                  PasteboardService, text_item)
from pymobiledevice3.remote.core_device.screen_capture_service import ScreenCaptureService
from pymobiledevice3.remote.userspace_tunnel import UserspaceRsdTunnel
from pymobiledevice3.services.webinspector import WebinspectorService

TURN = {"rot0": 0, "rot90": 270, "rot180": 180, "rot270": 90}  # degrees counter-clockwise
COMMAND, KEY_A, KEY_L, KEY_N, KEY_V, KEY_W, RETURN = 0xE3, 0x04, 0x0F, 0x11, 0x19, 0x1A, 0x28
BACKSPACE, DIGITS = 0x2A, {**{str(n): 0x1D + n for n in range(1, 10)}, "0": 0x27, ".": 0x37, "-": 0x2D}
SAFARI = "com.apple.mobilesafari"
TAB = os.path.join(tempfile.gettempdir(), "latch_ipad_tab.json")  # which tab was Latch's own


def find_orientation(info) -> str:
    if isinstance(info, dict):
        if isinstance(info.get("currentOrientation"), str):
            return info["currentOrientation"]
        info = list(info.values())
    if isinstance(info, list):
        for item in info:
            found = find_orientation(item)
            if found:
                return found
    return ""


class IPad:
    async def open(self) -> None:
        self.tunnel = None
        await self.connect()
        self.inspector = self.session = None
        self.camera, self.filming, self.shutter = None, False, asyncio.Lock()  # the task that films
        self.mine = None  # the tab Latch opened; the user's own tabs are never read

    async def connect(self) -> None:
        if self.tunnel is not None:  # there can be only one, and a broken one still counts
            try:
                await asyncio.wait_for(self.tunnel.aclose(), 15)
            except Exception:
                pass
        self.tunnel = UserspaceRsdTunnel()
        rsd = self.rsd = await self.tunnel.aopen()
        self.capture, self.hid = ScreenCaptureService(rsd), IndigoHIDService(rsd)
        self.keys, self.board = UniversalHIDServiceService(rsd), PasteboardService(rsd)
        self.apps, self.info = AppServiceService(rsd), DeviceInfoService(rsd)
        for service in (self.capture, self.hid, self.keys, self.board, self.apps, self.info):
            await service.__aenter__()
        self.display = await self.capture.active_display_unique_id()
        self.keyboard = None

    async def turn(self) -> str:
        """Asked before every touch and picture, so a connection that has ended is noticed here, before anything is lost."""
        try:
            info = await asyncio.wait_for(self.info.get_display_info(), 10)
        except Exception:
            await self.connect()
            info = await self.info.get_display_info()
        return find_orientation(info) or "rot0"

    async def shoot(self) -> dict:
        """The picture service ends its connection after some minutes; the others mostly stay."""
        ways = (None, self.new_capture, self.connect)
        for n, mend in enumerate(ways, 1):
            try:
                if mend:
                    await mend()
                return await asyncio.wait_for(self.capture.capture_screenshot(display_unique_id=self.display), 6 if n == 1 else 20)
            except Exception:
                if n == len(ways):
                    raise

    async def new_capture(self) -> None:
        self.capture = ScreenCaptureService(self.rsd)
        await asyncio.wait_for(self.capture.__aenter__(), 10)

    async def screenshot(self) -> str:
        async with self.shutter:  # the iPad takes one picture at a time
            shot = await self.shoot()
        image = Image.open(io.BytesIO(shot["image"])).convert("RGB")
        image = image.rotate(TURN.get(await self.turn(), 0), expand=True)
        image = image.resize((image.width // 2, image.height // 2))
        out = io.BytesIO()
        image.save(out, "JPEG", quality=70)
        return base64.b64encode(out.getvalue()).decode("ascii")

    async def film(self, folder: str) -> None:
        """Pictures of the screen, one after the other as fast as they come, until `cut`. Their names say when."""
        await self.cut()
        await self.screenshot()  # wakes a connection that has gone to sleep, else the film stays empty

        self.marks, self.began, self.folder = [], time.monotonic(), folder

        async def go():
            began = self.began
            while self.filming:
                try:
                    shot = await self.screenshot()
                except Exception:  # one missed picture does not end the film
                    await asyncio.sleep(0.1)
                    continue
                with open(os.path.join(folder, f"{int((time.monotonic() - began) * 1000):07}.jpg"), "wb") as out:
                    out.write(base64.b64decode(shot))
        self.filming = True
        self.camera = asyncio.ensure_future(self.stream(go))

    async def cut(self) -> None:
        if self.camera:
            self.filming = False  # the picture being taken is finished first
            await asyncio.wait([self.camera], timeout=12)
            self.camera = None
            with open(os.path.join(self.folder, "marks.json"), "w", encoding="utf-8") as out:
                json.dump(self.marks, out)

    async def stream(self, pictures) -> None:
        """The iPad's own live picture, about 50 a second, kept as it comes; single pictures, two a second, only when it cannot be had."""
        try:
            from pymobiledevice3.remote.core_device.device_info import select_display
            from pymobiledevice3.remote.core_device.display_service import DisplayService
            from pymobiledevice3.remote.core_device.screen_stream import depacketize_hevc, open_media_receiver
            from pymobiledevice3.remote.core_device.rtp import extend_sequence, rtcp_receiver_report, rtcp_sdes
            display = int(select_display(await self.info.get_display_info())["displayId"])
            times, now, part, last = [], [], bytearray(), time.monotonic()
            async with DisplayService(self.rsd) as service:
                receiver, address = open_media_receiver(service, (4 * 1024 * 1024, 1024 * 1024))
                try:
                    answer = await asyncio.wait_for(service.start_video_stream(receiver_ip=address, receiver_port=receiver.port, sender_ip=self.rsd.service.address[0], display_id=display), 12)
                    config = answer["connection"]["streamConfig"]
                    mine, its = int(config["RemoteSSRC"]), int(config["LocalSSRC"])  # named from where the iPad stands
                    back = (self.rsd.service.address[0], int(config["SourcePort"]))
                    highest, told = 0, time.monotonic()
                    with open(os.path.join(self.folder, "film.h265"), "wb") as out:
                        while self.filming:
                            try:
                                packet = await asyncio.wait_for(receiver.recv(), 0.5)
                            except asyncio.TimeoutError:
                                if time.monotonic() - last > (3 if times else 6):  # it sends all the time, also when nothing moves
                                    raise RuntimeError("the live picture stopped")
                                continue
                            if len(packet) < 13 or packet[0] >> 6 != 2 or 64 <= packet[1] & 127 <= 95:
                                continue
                            last = time.monotonic()
                            highest = extend_sequence(highest, int.from_bytes(packet[2:4], "big"))
                            if last - told > 1:  # without a word from the viewer the iPad ends the stream after 20 seconds
                                told = last
                                await receiver.sendto(rtcp_receiver_report(mine, its, highest) + rtcp_sdes(mine), *back)
                            start = 12 + 4 * (packet[0] & 15)
                            if packet[0] & 16:
                                start += 4 + 4 * int.from_bytes(packet[start + 2:start + 4], "big")
                            ready = []
                            depacketize_hevc(packet[start:], part, ready)
                            now += ready
                            if packet[1] & 128 and now:  # the picture is complete
                                out.write(b"".join(b"\0\0\0\1" + bytes(n) for n in now))
                                times.append([int.from_bytes(packet[4:8], "big"), int((time.monotonic() - self.began) * 1000)])
                                now = []
                finally:
                    with open(os.path.join(self.folder, "film.json"), "w", encoding="utf-8") as out:
                        json.dump({"times": times, "turn": TURN.get(await self.turn(), 0)}, out)
                    try:
                        await asyncio.wait_for(service.stop_media_stream(stop_all=True), 5)
                    except Exception:
                        pass
                    receiver.close()
        except Exception:
            if self.filming:
                await pictures()

    async def glide(self, x: float, y1: float, y2: float) -> None:
        """A finger that pulls the page and rests before it lets go, so that it stops where it was left."""
        long = max(0.4, abs(y2 - y1) / 0.45)  # as fast as people scroll who show somebody a page
        await self.mark("glide", x, y1, x, y2, round(long * 1000))
        begun, part = time.monotonic(), 0.0
        at = await self.native(x, y1)
        await self.hid.send_digitizer(*at, DIGITIZER_EVENT_START)
        while part < 1:  # by the clock: Windows waits longer than it is told to
            await asyncio.sleep(0.012)
            part = min(1.0, (time.monotonic() - begun) / long)
            at = await self.native(x, y1 + (y2 - y1) * (1 - math.cos(math.pi * part)) / 2)
            await self.hid.send_digitizer(*at, DIGITIZER_EVENT_POSITION)
        await asyncio.sleep(0.12)
        await self.hid.send_digitizer(*at, DIGITIZER_EVENT_END)

    async def mark(self, kind: str, *at: float) -> None:
        """Where the screen was touched, and when: drawn into the film afterwards, as a viewer cannot see a finger."""
        if self.filming:
            self.marks.append([int((time.monotonic() - self.began) * 1000), kind, *at])

    async def native(self, x: float, y: float):
        """Upright screen position to the panel's own."""
        u, v = min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)
        return {"rot0": (u, v), "rot90": (v, 1 - u), "rot180": (1 - u, 1 - v),
                "rot270": (1 - v, u)}[await self.turn()]

    async def tap(self, x: float, y: float) -> None:
        await self.mark("tap", x, y)
        await self.hid.tap(*await self.native(x, y), 0.08)

    async def hold(self, x: float, y: float) -> None:
        await self.mark("tap", x, y)
        await self.hid.tap(*await self.native(x, y), 1.0)

    async def swipe(self, x1: float, y1: float, x2: float, y2: float) -> None:
        await self.mark("swipe", x1, y1, x2, y2)
        await self.hid.drag(*await self.native(x1, y1), *await self.native(x2, y2))

    async def press(self, *held: int) -> None:
        if self.keyboard is None:
            self.keyboard = await self.keys.create_keyboard_service()
        if len(held) > 1:
            await self.keys.send_keyboard(self.keyboard, held[:-1])
            await asyncio.sleep(0.04)
        await self.keys.send_keyboard(self.keyboard, held)
        await asyncio.sleep(0.04)
        await self.keys.send_keyboard(self.keyboard, ())

    async def key(self, held: list) -> None:
        await self.press(*held)

    async def type(self, text: str) -> None:
        """Replace what the focused box holds. Pasting is kept for words: iPadOS may ask whether it is allowed, and nobody is there to answer. (Words by key would be capitalised and corrected.)"""
        if all(c in DIGITS for c in text):  # also nothing at all
            await self.press(COMMAND, KEY_A)
            for c in text or [""]:
                await self.press(DIGITS[c] if c else BACKSPACE)
            return
        await self.board.set([text_item(text)], GENERAL_PASTEBOARD)
        await self.press(COMMAND, KEY_A)
        await self.press(COMMAND, KEY_V)

    async def home(self) -> None:
        await self.hid.send_button(0x0C, 0x40, 1)
        await asyncio.sleep(0.1)
        await self.hid.send_button(0x0C, 0x40, 2)

    async def ready(self) -> str:
        """"ok", or "locked". A locked iPad opens no page and gives no reason."""
        lockdown = await asyncio.wait_for(create_using_usbmux(), 15)
        value = lockdown.get_value(key="PasswordProtected")
        if asyncio.iscoroutine(value):
            value = await asyncio.wait_for(value, 10)
        return "locked" if value else "ok"

    async def safari(self) -> None:
        await self.apps.launch_application(SAFARI, kill_existing=False)

    async def pages(self) -> list:
        """Connecting takes 9 seconds, so an open connection is asked again."""
        if self.inspector is None:
            self.inspector = WebinspectorService(lockdown=await create_using_usbmux())
            await self.inspector.connect()
        return [p for p in await self.inspector.get_open_application_pages(timeout=1)
                if str(getattr(p.page, "web_url", "")).startswith(("http", "about:"))]

    async def go(self, url: str) -> None:
        """Opens an address in Latch's own tab; the first time, that tab too."""
        if self.mine is not None:
            try:
                await self.leave_for(url)
                return
            except Exception:  # the tab was closed
                self.mine = None
                await self.detach()
        await self.turn()  # a connection that ended while the iPad was locked is made anew; keys sent into it only hang
        await self.safari()
        await asyncio.sleep(2.5)  # keys pressed while it still comes up are lost
        there = await self.pages()
        if await self.last_one(there):
            await self.leave_for(url)
            return
        before = {p.page.id_ for p in there}
        await self.press(COMMAND, KEY_N)  # a normal window of its own, never a private one; no name of another tab is seen in it
        await asyncio.sleep(2.5)
        await self.press(COMMAND, KEY_L)
        await asyncio.sleep(0.4)
        await self.board.set([text_item(url)], GENERAL_PASTEBOARD)
        await self.press(COMMAND, KEY_V)
        await asyncio.sleep(0.4)
        await self.press(RETURN)
        for _ in range(10):
            await asyncio.sleep(1)
            new = [p for p in await self.pages() if p.page.id_ not in before and url.split("/")[2] in p.page.web_url]
            if new:
                self.mine = new[0].page.id_
                with open(TAB, "w", encoding="utf-8") as out:
                    json.dump([str(new[0].application.id_), str(self.mine)], out)
                # Nothing is closed: in this window it is alone, so "close other tabs" closed itself, and the home screen or a private window came up behind it.
                return
        raise RuntimeError("Safari opened no new tab on the iPad, or Web Inspector is off")

    async def last_one(self, there: list) -> bool:
        """The tab of the last run, when it is still in front: known by its number in this very run of Safari. No other tab is looked into."""
        try:
            with open(TAB, encoding="utf-8") as kept:
                known = json.load(kept)
            self.mine = next(p.page.id_ for p in there if [str(p.application.id_), str(p.page.id_)] == known)
            if await self.evaluate("document.visibilityState") == "visible":
                return True
        except Exception:
            pass
        self.mine = self.session = None
        return False

    async def leave_for(self, url: str) -> None:
        """The connection outlives a change of the page. Back only when the old page is gone, else it would be taken for the new one."""
        inside = await self.evaluate(f"""(() => {{ const to = new URL({json.dumps(url)}), inside = to.href.includes('#') && to.href.split('#')[0] === location.href.split('#')[0];
          window.__leaving = !inside; setTimeout(() => location.assign(to.href), 100); return String(inside); }})()""")
        await asyncio.sleep(0.5)
        end = time.monotonic() + 20
        while str(inside) != "true" and time.monotonic() < end:
            try:
                if await self.evaluate("String(window.__leaving)") != "true":
                    return
            except Exception:  # between two pages
                pass
            await asyncio.sleep(0.2)

    async def leave(self) -> str:
        """Closes Latch's own tab once all is done. Only when that tab is surely the one in front: the keys close whatever is there."""
        if self.mine is None or await self.evaluate("document.visibilityState + document.hasFocus()") not in ("visibletrue", "visiblefalse"):
            return "not in front"
        await self.turn()
        await self.press(COMMAND, KEY_W)
        await asyncio.sleep(1.5)
        gone = all(p.page.id_ != self.mine for p in await self.pages())
        await self.detach()
        self.mine = None
        if gone and os.path.exists(TAB):
            os.remove(TAB)
        return "closed" if gone else "still there"

    async def evaluate(self, js: str) -> str:
        """Keeps one inspector session; a new one is made when it stops answering."""
        for attempt in (1, 2):
            try:
                if self.session is None:
                    self.session = await asyncio.wait_for(self.attach(), 20)
                return await asyncio.wait_for(self.session.runtime_evaluate(js, return_by_value=True),
                                              2.5 if attempt == 1 else 20)
            except Exception:
                await self.detach()
                if attempt == 2:
                    raise

    async def attach(self):
        if self.mine is None:
            raise RuntimeError("No page was opened on the iPad yet")
        page = next((p for p in await self.pages() if p.page.id_ == self.mine), None)
        if page is None:
            raise RuntimeError("Latch's tab on the iPad was closed")
        return await self.inspector.inspector_session(page.application, page.page)

    async def detach(self) -> None:
        if self.inspector is not None:
            try:
                await asyncio.wait_for(self.inspector.close(), 1)
            except Exception:
                pass
        self.inspector = self.session = None

    async def do(self, request: dict):
        op = request.pop("op")
        if op == "eval":
            return await self.evaluate(request["js"])
        if op == "ready":
            return await self.ready()
        if op == "reset":  # a new page is coming: the old inspector session is no use
            await self.detach()
            return "ok"
        if op == "mark":
            await self.mark("box", request["x1"], request["y1"], request["x2"], request["y2"])
            return "ok"
        if op == "leave":
            return await self.leave()
        if op == "screenshot":
            return await self.screenshot()
        await {"tap": self.tap, "swipe": self.swipe, "key": self.key, "type": self.type, "home": self.home,
               "safari": self.safari, "go": self.go, "hold": self.hold, "film": self.film, "cut": self.cut, "glide": self.glide}[op](**request)
        return "ok"


async def main() -> None:
    ipad = IPad()
    loop = asyncio.get_running_loop()
    ready = False
    while True:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        if not line:
            break
        try:
            if not ready:
                await ipad.open()
                ready = True
            reply = {"value": await asyncio.wait_for(ipad.do(json.loads(line)), 110)}
        except Exception as exc:
            reply = {"error": f"{type(exc).__name__}: {exc}"[:300]}
        print(json.dumps(reply), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
