"""Shared helpers for the static A-Z sign scripts (no need to run this file)."""

import queue
import socket
import threading
import time
from collections import Counter, deque

import numpy as np
import serial
from serial.tools import list_ports

# Static signs only. H, J, Y are dynamic (separate project); C, I, L, O, U, V are
# already covered by the single-hand project, so they are left out here.
EXCLUDED = "HJYCILOUV"
LETTERS = [c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in EXCLUDED]

N_FLEX = 5
N_VALUES = 8       # 5 flex + ADXL345 x,y,z per glove
ADC_MAX = 4095
STALE_S = 0.5      # a glove silent for this long counts as "no data"


def hand_columns(h):
    """Column names for one glove, e.g. R1..R5, RX, RY, RZ."""
    return [f"{h}{i}" for i in range(1, N_FLEX + 1)] + [f"{h}X", f"{h}Y", f"{h}Z"]


class GloveReader(threading.Thread):
    """Reads one glove continuously and keeps only the latest valid reading."""

    def __init__(self, port, baud, tag):
        super().__init__(daemon=True)
        self.tag = tag
        self.ser = port if hasattr(port, "readline") else serial.Serial(port, baud, timeout=1)
        self.ser.timeout = 1
        self.lock = threading.Lock()
        self.latest, self.latest_t = None, 0.0
        self.bad_lines = 0
        self.running = True

    def parse(self, line):
        parts = line.strip().split(",")
        if len(parts) != N_VALUES + 1 or parts[0] != self.tag:
            return None
        try:
            vals = [int(p) for p in parts[1:]]
        except ValueError:
            return None
        if any(v < 0 or v > ADC_MAX for v in vals[:N_FLEX]):
            return None
        return vals

    def run(self):
        while self.running:
            try:
                line = self.ser.readline().decode("utf-8", errors="ignore")
            except serial.SerialException:
                break
            if not line or line.startswith("#"):
                continue
            vals = self.parse(line)
            with self.lock:
                if vals is None:
                    self.bad_lines += 1
                else:
                    self.latest, self.latest_t = vals, time.time()

    def get(self):
        with self.lock:
            if self.latest is None or time.time() - self.latest_t > STALE_S:
                return None
            return list(self.latest)

    def flush(self):
        self.ser.reset_input_buffer()
        with self.lock:
            self.latest = None

    def close(self):
        self.running = False
        self.ser.close()


def detect_gloves(baud, need, skip=(), seconds=4.0, notes=None):
    """Scan the COM ports and find which one carries each glove tag (R / L).
    Returns {tag: open Serial} for the tags in `need`. Ports stay open so the
    ESP32 isn't reset a second time. `notes` collects a reason for every port
    that was not used."""
    notes = notes if notes is not None else []
    found = {}
    for dev in [p.device for p in list_ports.comports()]:
        if dev in skip or len(found) == len(need):
            continue
        try:
            ser = serial.Serial(dev, baud, timeout=0.3)
        except (serial.SerialException, OSError):
            notes.append(f"{dev}: could not be opened (another program is using it, "
                         "e.g. Arduino Serial Monitor or a previous run)")
            continue
        tag, last, other, end = None, "", None, time.time() + seconds
        while time.time() < end and tag is None:
            try:
                line = ser.readline().decode("utf-8", errors="ignore").strip()
            except serial.SerialException:
                break
            if line:
                last = line
            parts = line.split(",")
            if len(parts) == N_VALUES + 1 and parts[0] in ("R", "L"):
                try:
                    [int(p) for p in parts[1:]]
                except ValueError:
                    continue
                if parts[0] in need:
                    tag = parts[0]
                else:
                    other = parts[0]
                    break
        if tag and tag not in found:
            found[tag] = ser
            print(f"  found {'right' if tag == 'R' else 'left'} glove on {dev}")
            continue
        ser.close()
        if tag:
            notes.append(f"{dev}: sends glove tag '{tag}', but that glove was already found on "
                         "another port. Both gloves are flashed with the same GLOVE_ID.")
        elif other:
            notes.append(f"{dev}: sends glove tag '{other}', which was not needed here")
        elif last:
            notes.append(f"{dev}: opened, but it is not sending glove data (last line: {last[:40]!r}). "
                         "Wrong firmware, wrong board, or not a glove port.")
        else:
            notes.append(f"{dev}: opened, but nothing was received in {seconds:g} s "
                         "(not a glove, board still booting, or sketch not running).")
    return found


class UdpLine:
    """Looks like a serial port to GloveReader (readline / timeout / reset_input_buffer / close),
    but the lines come from Wi-Fi packets of one glove."""

    def __init__(self, tag):
        self.tag, self.timeout = tag, 1.0
        self.q = queue.Queue(maxsize=300)

    def put(self, line):
        try:
            self.q.put_nowait(line)
        except queue.Full:                       # reader fell behind: drop the oldest line
            try:
                self.q.get_nowait()
                self.q.put_nowait(line)
            except (queue.Empty, queue.Full):
                pass

    def readline(self):
        try:
            return self.q.get(timeout=self.timeout)
        except queue.Empty:
            return b""

    def reset_input_buffer(self):
        while True:
            try:
                self.q.get_nowait()
            except queue.Empty:
                return

    def close(self):
        pass


class LineSorter:
    """Sorts glove text lines (starting with R or L) into one UdpLine per glove and keeps statistics.
    Shared by the Wi-Fi (UDP) and MQTT receivers."""

    def _sorter_init(self):
        self.lines = {"R": UdpLine("R"), "L": UdpLine("L")}
        self.stats = {t: {"n": 0, "first": 0.0, "last": 0.0, "max_gap": 0.0, "addr": None, "line": ""}
                      for t in "RL"}
        self.other, self.other_samples = 0, []

    def ingest(self, line, src):
        line = line.strip()
        if not line:
            return
        now = time.time()
        tag = line.split(",", 1)[0].strip()
        if tag not in self.lines:
            self.other += 1
            if len(self.other_samples) < 5:
                self.other_samples.append((src, line[:70]))
            return
        st = self.stats[tag]
        if st["n"]:
            st["max_gap"] = max(st["max_gap"], now - st["last"])
        else:
            st["first"] = now
        st["n"] += 1
        st["last"], st["addr"], st["line"] = now, src, line
        self.lines[tag].put((line + "\n").encode())


class UdpHub(threading.Thread, LineSorter):
    """Listens on one UDP port and sorts glove packets per glove."""

    def __init__(self, port=4210):
        threading.Thread.__init__(self, daemon=True)
        self._sorter_init()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.sock.bind(("", port))
        except OSError as e:
            raise SystemExit(f"Cannot listen on UDP port {port}: {e}\n"
                             "Another copy of the program may still be running. Close it, or use --udp-port.")
        self.sock.settimeout(0.5)
        self.port, self.running = port, True

    def run(self):
        while self.running:
            try:
                data, addr = self.sock.recvfrom(512)
            except socket.timeout:
                continue
            except OSError:
                break
            for line in data.decode("utf-8", errors="ignore").splitlines():
                self.ingest(line, addr[0])

    def close(self):
        self.running = False
        try:
            self.sock.close()
        except OSError:
            pass


class MqttHub(LineSorter):
    """Subscribes to <prefix>/# on an MQTT broker; every message is one glove line.
    Needs:  pip install paho-mqtt"""

    def __init__(self, host, port=1883, prefix="isl-yash"):
        try:
            import paho.mqtt.client as mqtt
        except ImportError:
            raise SystemExit("MQTT needs the paho-mqtt package:  py -m pip install paho-mqtt")
        self._sorter_init()
        self.host, self.port, self.prefix, self.connected = host, port, prefix, False
        try:
            self.client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)     # paho-mqtt 2.x
        except AttributeError:
            self.client = mqtt.Client()                                     # paho-mqtt 1.x

        def on_connect(client, userdata, flags, rc, *extra):
            self.connected = True
            client.subscribe(f"{prefix}/#", qos=0)

        def on_disconnect(client, userdata, *args):
            self.connected = False

        def on_message(client, userdata, msg):
            self.ingest(msg.payload.decode("utf-8", errors="ignore"), "broker")

        self.client.on_connect, self.client.on_disconnect, self.client.on_message = \
            on_connect, on_disconnect, on_message
        try:
            self.client.connect(host, port, keepalive=30)
        except OSError as e:
            raise SystemExit(f"Cannot reach the MQTT broker at {host}:{port}: {e}\n"
                             "Local broker: is Mosquitto running, and is Windows Firewall allowing port 1883? "
                             "Public broker: check the internet connection.")

    def start(self):
        self.client.loop_start()

    def close(self):
        try:
            self.client.loop_stop()
            self.client.disconnect()
        except Exception:  # noqa: BLE001
            pass


class Hands:
    """One or two gloves. get() returns the paired reading (right then left).
    Ports are found automatically; --right-port/--left-port only override."""

    def __init__(self, right_port=None, left_port=None, baud=115200, want="RL", wifi=False, udp_port=4210,
                 mqtt_host=None, mqtt_port=1883, mqtt_topic="isl-yash"):
        self.hub = None
        explicit = {"R": right_port, "L": left_port}
        wireless = bool(wifi or mqtt_host)
        wanted = [h for h in "RL" if h in want or (explicit[h] and not wireless)]
        if not wanted:
            raise SystemExit("No gloves requested.")
        if mqtt_host:
            self._init_hub(MqttHub(mqtt_host, mqtt_port, mqtt_topic), wanted, baud,
                           f"MQTT broker {mqtt_host}:{mqtt_port}, topic {mqtt_topic}/#",
                           "Check: both gloves powered and their Serial Monitor says 'published'; the broker is "
                           "running (local Mosquitto, or the public one reachable); the gloves and the laptop use "
                           "the SAME broker host and topic prefix; run check_wifi.py --mqtt HOST for details.",
                           wait_s=15.0)
            return
        if wifi:
            self._init_hub(UdpHub(udp_port), wanted, baud, f"Wi-Fi (UDP port {udp_port})",
                           "Check: glove powered and its Serial Monitor says 'connected'; the laptop is on the "
                           "SAME Wi-Fi (phone hotspot recommended; some networks block this); Windows Firewall "
                           "allowed Python on private networks; in the firmware HOST_IP set to the laptop's IP if "
                           "broadcast is blocked; run check_wifi.py for details.")
            return
        need = [h for h in wanted if not explicit[h]]
        found, notes = {}, []
        if need:
            print("Looking for gloves on the COM ports (takes a few seconds)...")
            found = detect_gloves(baud, need, skip={p for p in explicit.values() if p}, notes=notes)
        missing = [h for h in need if h not in found]
        if missing:
            for ser in found.values():
                ser.close()
            seen = ", ".join(p.device for p in list_ports.comports()) or "none"
            detail = "".join(f"\n  - {n}" for n in notes)
            raise SystemExit(
                f"Could not find the {' and '.join('right' if h == 'R' else 'left' for h in missing)} "
                f"glove. COM ports seen: {seen}.\n"
                f"Per port:{detail or ' (no other ports)'}\n"
                "Check: USB cable plugged in, firmware flashed with the right GLOVE_ID, "
                "Serial Monitor / other scripts closed.")
        self.readers = {h: GloveReader(explicit[h] or found[h], baud, h) for h in wanted}
        for r in self.readers.values():
            r.start()

    def _init_hub(self, hub, wanted, baud, label, hint, wait_s=10.0):
        self.hub = hub
        self.hub.start()
        print(f"Waiting for the gloves on {label} (up to {wait_s:g} s)...")
        end = time.time() + wait_s
        while time.time() < end and any(self.hub.stats[h]["n"] < 5 for h in wanted):
            time.sleep(0.1)
        missing = [h for h in wanted if self.hub.stats[h]["n"] < 5]
        if missing:
            seen = {h: self.hub.stats[h]["n"] for h in "RL"}
            other = self.hub.other
            self.hub.close()
            names = " and ".join("right" if h == "R" else "left" for h in missing)
            raise SystemExit(f"No data from the {names} glove. Messages seen: R={seen['R']}, L={seen['L']}, "
                             f"unrecognised={other}.\n{hint}")
        for h in wanted:
            print(f"  found {'right' if h == 'R' else 'left'} glove ({self.hub.stats[h]['addr']})")
        self.readers = {h: GloveReader(self.hub.lines[h], baud, h) for h in wanted}
        for r in self.readers.values():
            r.start()

    @property
    def hands(self):
        return [h for h in "RL" if h in self.readers]

    @property
    def columns(self):
        return [c for h in self.hands for c in hand_columns(h)]

    def get(self):
        out = []
        for h in self.hands:
            v = self.readers[h].get()
            if v is None:
                return None
            out += v
        return out

    def flush(self):
        for r in self.readers.values():
            r.flush()

    def bad_lines(self):
        return {h: r.bad_lines for h, r in self.readers.items()}

    def close(self):
        for r in self.readers.values():
            r.close()
        if self.hub:
            self.hub.close()


def predict(model, vals):
    """Return (label, confidence). Confidence is None if the model has no probabilities."""
    x = np.array([vals], dtype=float)
    if hasattr(model, "predict_proba"):
        p = model.predict_proba(x)[0]
        i = int(p.argmax())
        return model.classes_[i], float(p[i])
    return model.predict(x)[0], None


class Smoother:
    """Smooths per-reading predictions; returns a label only when it is stable."""

    def __init__(self, win, min_agree, min_conf):
        self.win, self.min_agree, self.min_conf = win, min_agree, min_conf
        self.hist = deque(maxlen=win)

    def clear(self):
        self.hist.clear()

    def push(self, pred):
        """pred = (label, conf). Returns (stable_label_or_None, agree, mean_conf)."""
        self.hist.append(pred)
        top, n = Counter(h[0] for h in self.hist).most_common(1)[0]
        agree = n / len(self.hist)
        confs = [c for l, c in self.hist if l == top and c is not None]
        mconf = float(np.mean(confs)) if confs else None
        ok = (len(self.hist) == self.win and agree >= self.min_agree
              and (mconf is None or mconf >= self.min_conf))
        return (top if ok else None), agree, mconf
