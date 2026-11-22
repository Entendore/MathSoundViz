#!/usr/bin/env python3
"""
Math Equation Sonifier & Video Maker Pro+ v4
=============================================
Flawless plotting, auto-zooming spectrograms, and reliable MP4 video exports.
"""

import sys, os, time, json, re, tempfile, subprocess, shutil
import numpy as np
from pathlib import Path

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QGridLayout, QLabel, QLineEdit, QComboBox, QPushButton, QSlider,
    QSpinBox, QDoubleSpinBox, QGroupBox, QFileDialog, QMessageBox,
    QProgressBar, QSizePolicy, QCheckBox, QDialog, QDialogButtonBox,
    QFormLayout, QInputDialog
)
from PySide6.QtCore import Qt, Signal, QThread, QTimer
from PySide6.QtGui import QFont, QColor, QPalette, QShortcut, QKeySequence

import matplotlib
matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

from scipy.signal import spectrogram as scipy_spectrogram
import sounddevice as sd
import wave

# ── Constants & Presets ─────────────────────────────────────────────
PRESETS_FILE = Path.home() / ".mathsonify_presets.json"

WAVEFORM_PRESETS = {
    "Pure Sine": ("sin(x)", 440), "Square Wave": ("np.sign(np.sin(x))", 440),
    "Sawtooth": ("2*(x/(2*np.pi) - np.floor(x/(2*np.pi)+0.5))", 440),
    "FM Synthesis": ("sin(x + 3*sin(2*x))", 440),
    "AM Synthesis": ("sin(x)*(0.5+0.5*sin(0.3*x))", 440),
}

SCAN_PRESETS = {
    "Parabola": ("x**2", -3, 3), "Gaussian": ("exp(-x**2)", -4, 4),
    "Sine Curve": ("sin(x)", -2*np.pi, 2*np.pi),
    "Damped Oscillation": ("sin(5*x)*exp(-x**2/5)", -5, 5),
}

SCALE_PRESETS = {
    "Major Scale": ("sin(x)*exp(-t*0.5)", -3, 3),
    "Pentatonic Run": ("sin(x)+0.5*cos(2*x)", -4, 4),
    "Chromatic Climb": ("x**2", -2, 2),
}

HARMONIC_PRESETS = {
    "Sawtooth 1/n": ("1/x", 20, 110), "Warm 1/n²": ("1/x**2", 20, 110),
    "Square Odd 1/n": ("1/x*(x%2==1).astype(float)", 20, 110),
}

MUSICAL_SCALES = {
    "Major": [0, 2, 4, 5, 7, 9, 11], "Natural Minor": [0, 2, 3, 5, 7, 8, 10],
    "Pentatonic": [0, 2, 4, 7, 9], "Blues": [0, 3, 5, 6, 7, 10],
    "Chromatic": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    "Whole Tone": [0, 2, 4, 6, 8, 10],
}

# ── Sonification Engine ────────────────────────────────────────────
class MathSonifier:
    SAFE_NS = {
        "sin": np.sin, "cos": np.cos, "tan": np.tan, "arcsin": np.arcsin,
        "arccos": np.arccos, "arctan": np.arctan, "sinh": np.sinh, "cosh": np.cosh,
        "tanh": np.tanh, "exp": np.exp, "log": np.log, "log10": np.log10,
        "log2": np.log2, "sqrt": np.sqrt, "abs": np.abs, "sign": np.sign,
        "pi": np.pi, "e": np.e, "np": np, "where": np.where, "floor": np.floor,
        "ceil": np.ceil,
        "float": float, "int": int,
    }

    def __init__(self, sr=44100): self.sr = sr

    def _eval(self, eq, extra_ns=None):
        ns = {**self.SAFE_NS, **(extra_ns or {})}
        result = eval(eq, {"__builtins__": {}}, ns)
        arr = np.asarray(result, dtype=np.float64)
        arr = np.nan_to_num(arr, posinf=np.nan, neginf=np.nan)
        arr = np.nan_to_num(arr, nan=0.0)
        return arr

    @staticmethod
    def apply_envelope(audio, sr, fade_in=0.05, fade_out=0.05):
        fi = min(int(fade_in * sr), len(audio)//2)
        fo = min(int(fade_out * sr), len(audio)//2)
        if fi > 0: audio[:fi] *= np.linspace(0, 1, fi)
        if fo > 0: audio[-fo:] *= np.linspace(1, 0, fo)
        return audio

    @staticmethod
    def apply_reverb(audio, sr, decay=0.3, delay_ms=80):
        if decay <= 0: return audio
        delay_samples = int(sr * delay_ms / 1000)
        result = np.copy(audio)
        for i in range(len(audio)):
            if i >= delay_samples: result[i] += decay * result[i - delay_samples]
        mx = np.max(np.abs(result))
        if mx > 1.0: result = result / mx * np.max(np.abs(audio))
        return result

    @staticmethod
    def calculate_max_freq(audio, sr):
        if len(audio) < 512: return 2000
        n = min(len(audio), 8192)
        fft_data = np.abs(np.fft.rfft(audio[:n]))
        fft_db = 20 * np.log10(fft_data + 1e-12)
        peak_db = np.max(fft_db)
        threshold = peak_db - 50
        freqs = np.fft.rfftfreq(n, 1/sr)
        valid_indices = np.where(fft_db[1:] > threshold)[0] + 1
        if len(valid_indices) > 0:
            max_f = freqs[valid_indices[-1]]
            return max(500, max_f * 1.2)
        return 2000

    def waveform(self, eq, base_freq=440, duration=5.0, amp=0.7, fade_in=0.05, fade_out=0.05):
        n = int(self.sr * duration); t = np.linspace(0, duration, n, endpoint=False)
        x = 2 * np.pi * base_freq * t
        y = self._eval(eq, {"x": x, "t": t, "n": np.arange(n, dtype=float)})
        y = np.clip(y * amp, -1, 1)
        return self.apply_envelope(y, self.sr, fade_in, fade_out), t

    def scan(self, eq, x_min=-3, x_max=3, duration=5.0, freq_min=200, freq_max=2000, amp=0.7, fade_in=0.05, fade_out=0.05):
        n = int(self.sr * duration); t = np.linspace(0, duration, n, endpoint=False)
        xv = np.linspace(x_min, x_max, n)
        yv = np.clip(self._eval(eq, {"x": xv, "t": t}), -1e6, 1e6)
        lo, hi = yv.min(), yv.max()
        yn = (yv - lo) / (hi - lo + 1e-12)
        freqs = freq_min + yn * (freq_max - freq_min)
        phase = np.cumsum(2 * np.pi * freqs / self.sr); sig = np.sin(phase) * amp
        return self.apply_envelope(sig, self.sr, fade_in, fade_out), t, xv, yv

    def scale_map(self, eq, x_min=-3, x_max=3, duration=5.0, base_midi=48, n_octaves=3, scale_name="Major", amp=0.7, fade_in=0.05, fade_out=0.05):
        n = int(self.sr * duration)
        t = np.linspace(0, duration, n, endpoint=False)
        xv = np.linspace(x_min, x_max, n)
        yv = np.clip(self._eval(eq, {"x": xv, "t": t}), -1e6, 1e6)
        lo, hi = yv.min(), yv.max()
        yn = (yv - lo) / (hi - lo + 1e-12)
        scale_intervals = MUSICAL_SCALES.get(scale_name, MUSICAL_SCALES["Major"])
        notes_per_octave = len(scale_intervals); total_notes = notes_per_octave * n_octaves
        midi_indices = np.clip((yn * total_notes).astype(int), 0, total_notes - 1)
        oct_shift = midi_indices // notes_per_octave; note_shift = midi_indices % notes_per_octave
        midi_notes = base_midi + (oct_shift * 12) + np.array([scale_intervals[n] for n in note_shift])
        freqs = 440.0 * 2.0**((midi_notes - 69) / 12.0)
        phase = np.cumsum(2 * np.pi * freqs / self.sr); sig = np.sin(phase) * amp
        return self.apply_envelope(sig, self.sr, fade_in, fade_out), t, xv, yv

    def harmonic(self, eq, n_harmonics=16, base_freq=110, duration=5.0, amp=0.7, fade_in=0.05, fade_out=0.05):
        n = int(self.sr * duration); t = np.linspace(0, duration, n, endpoint=False)
        h_idx = np.arange(1, n_harmonics + 1, dtype=float)
        a = self._eval(eq, {"x": h_idx, "N": float(n_harmonics)}); a = np.clip(a, -1, 1)
        mx = np.max(np.abs(a))
        if mx > 0: a /= mx
        sig = np.zeros(n)
        for i, ai in enumerate(a): sig += ai * np.sin(2 * np.pi * base_freq * (i + 1) * t)
        mx2 = np.max(np.abs(sig))
        if mx2 > 0: sig = sig / mx2 * amp
        return self.apply_envelope(sig, self.sr, fade_in, fade_out), t, a


# ── Threading ──────────────────────────────────────────────────────
class GenerateThread(QThread):
    finished = Signal(object, str, object, float, dict)
    error = Signal(str)                                  

    def __init__(self, sonifier, mode, eq, params):
        super().__init__()
        self.sonifier = sonifier; self.mode = mode; self.eq = eq; self.params = params

    def run(self):
        try:
            p = self.params; sx = sy = ha = None; base_f = 0
            if self.mode == "Waveform":
                audio, t = self.sonifier.waveform(self.eq, p['freq'], p['dur'], p['amp'], p['fi'], p['fo'])
                base_f = p['freq']
            elif self.mode == "Scan":
                audio, t, sx, sy = self.sonifier.scan(self.eq, p['xmin'], p['xmax'], p['dur'], p['fmin'], p['fmax'], p['amp'], p['fi'], p['fo'])
            elif self.mode == "Scale Mapper":
                audio, t, sx, sy = self.sonifier.scale_map(self.eq, p['xmin'], p['xmax'], p['dur'], p['base_midi'], p['octaves'], p['scale'], p['amp'], p['fi'], p['fo'])
            elif self.mode == "Harmonic":
                audio, t, ha = self.sonifier.harmonic(self.eq, p['nharm'], p['freq'], p['dur'], p['amp'], p['fi'], p['fo'])
                base_f = p['freq']

            audio = MathSonifier.apply_reverb(audio, self.sonifier.sr, decay=p['reverb'], delay_ms=80)
            audio = np.clip(audio, -1.0, 1.0)

            max_f = MathSonifier.calculate_max_freq(audio, self.sonifier.sr)

            extra = {
                "scan_x": sx, "scan_y": sy,
                "harm_a": ha, "base_freq": base_f,
            }
            self.finished.emit(audio, self.mode, self.eq, max_f, extra)
        except Exception as e:
            self.error.emit(str(e))                          


class VideoExportThread(QThread):
    progress = Signal(int)
    finished = Signal(str)

    def __init__(self, canvas, audio, sr, out_path, settings, eq_text):
        super().__init__()
        self.canvas = canvas; self.audio = audio; self.sr = sr
        self.out_path = out_path; self.settings = settings; self.eq_text = eq_text

    def run(self):
        dur = len(self.audio) / self.sr; fps = self.settings["fps"]
        n_frames = int(dur * fps); w, h = self.settings["resolution"]

        tmp_dir = tempfile.mkdtemp(prefix="mathsonify_")
        wav_path = os.path.join(tmp_dir, "audio.wav")
        self._write_wav(wav_path)

        orig_size = self.canvas.fig.get_size_inches()
        orig_dpi = self.canvas.fig.get_dpi()

        dpi = 100
        self.canvas.fig.set_dpi(dpi)
        self.canvas.fig.set_size_inches(w / dpi, h / dpi)

        try:
            for i in range(n_frames):
                t = i / fps
                self.canvas.set_cursor(t)
                frame_path = os.path.join(tmp_dir, f"frame_{i:05d}.png")
                self.canvas.fig.savefig(frame_path, dpi=dpi, facecolor=self.canvas.fig.get_facecolor())
                self.progress.emit(int(50 * (i + 1) / n_frames))

            self.canvas.clear_cursor()

            self.canvas.fig.set_size_inches(*orig_size)
            self.canvas.fig.set_dpi(orig_dpi)
            self.canvas.draw()

            cmd = [
                "ffmpeg", "-y",
                "-framerate", str(fps),
                "-i", os.path.join(tmp_dir, "frame_%05d.png"),
                "-i", wav_path,
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast",
                "-c:a", "aac", "-b:a", "192k",
                "-shortest",
                self.out_path
            ]

            try:
                subprocess.run(cmd, capture_output=True, timeout=300, check=True)
                self.finished.emit(f"Video exported successfully: {self.out_path}")
            except FileNotFoundError:
                self.finished.emit(
                    "FFmpeg not found! Video frames and audio were saved, but MP4 merging failed.\n"
                    f"Frames: {tmp_dir}\n"
                    f"Audio: {wav_path}\n\n"
                    "Please install FFmpeg and ensure it is in your system PATH."
                )
                return
            except subprocess.CalledProcessError as e:
                self.finished.emit(f"FFmpeg Error:\n{e.stderr.decode('utf-8', errors='ignore')[-500:]}")
                return

            shutil.rmtree(tmp_dir)

        except Exception as e:
            self.finished.emit(f"Export Error: {str(e)}")
        finally:
            self.canvas.fig.set_size_inches(*orig_size)
            self.canvas.fig.set_dpi(orig_dpi)
            self.canvas.draw()

    def _write_wav(self, path):
        data = (self.audio * 32767).astype(np.int16)
        with wave.open(path, "w") as wf:
            wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(self.sr)
            wf.writeframes(data.tobytes())


# ── LaTeX Canvas ───────────────────────────────────────────────────
def clean_eq_for_latex(eq_str):
    s = eq_str
    s = re.sub(r'np\.', '', s); s = re.sub(r'\*\*', r'^', s); s = re.sub(r'\*', r' \\times ', s)
    s = re.sub(r'sin', r'\\sin', s); s = re.sub(r'cos', r'\\cos', s); s = re.sub(r'tan', r'\\tan', s)
    s = re.sub(r'exp', r'\\exp', s); s = re.sub(r'log', r'\\log', s); s = re.sub(r'sqrt', r'\\sqrt', s)
    s = re.sub(r'pi', r'\\pi', s)
    return f"${s}$"

class LatexCanvas(FigureCanvas):
    def __init__(self, parent=None):
        self.fig = Figure(figsize=(14, 1.2), dpi=100, facecolor="#0f0f1a")
        super().__init__(self.fig); self.setParent(parent)
        self.ax = self.fig.add_subplot(111); self.ax.set_facecolor("#0f0f1a"); self.ax.axis('off')
        self.fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.05)
        self.setFixedHeight(50); self.set_equation("y = \\sin(x)")

    def set_equation(self, eq_text):
        try:
            self.ax.clear(); self.ax.axis('off')
            self.ax.text(0.5, 0.5, eq_text, ha='center', va='center', fontsize=18, color="#00ccff", math_fontfamily='cm')
            self.draw_idle()
        except:
            pass


# ── Visualisation Canvas ───────────────────────────────────────────
class VizCanvas(FigureCanvas):
    def __init__(self, parent=None):
        self.fig = Figure(figsize=(14, 8), dpi=100, facecolor="#0f0f1a")
        super().__init__(self.fig); self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        gs = gridspec.GridSpec(2, 2, figure=self.fig, height_ratios=[1, 1.3], hspace=0.38, wspace=0.28, left=0.06, right=0.97, top=0.94, bottom=0.07)
        self.ax_eq  = self.fig.add_subplot(gs[0, 0]); self.ax_wav = self.fig.add_subplot(gs[0, 1])
        self.ax_spg = self.fig.add_subplot(gs[1, :])

        self.audio = None; self.sr = 44100; self.eq_text = ""; self.mode = "Waveform"
        self.scan_x = None; self.scan_y = None; self.harm_a = None; self.base_freq = 440
        self.spg_cmap = "magma"; self.auto_freq_max = 4000
        self.cursor_lines = []; self._style_axes(); self._placeholder()

    def _style_axes(self):
        for ax in (self.ax_eq, self.ax_wav, self.ax_spg):
            ax.set_facecolor("#12122a")
            for s in ax.spines.values(): s.set_color("#303060")
            ax.tick_params(colors="#8888aa", labelsize=8)

    def _placeholder(self):
        for ax, title in ((self.ax_eq, "Equation"), (self.ax_wav, "Waveform"), (self.ax_spg, "Spectrogram")):
            ax.clear(); ax.set_facecolor("#12122a"); ax.set_title(title, color="#ccccee", fontsize=11, fontweight="bold")
            ax.text(0.5, 0.5, "Generate to visualise", ha="center", va="center", color="#444466", fontsize=13, transform=ax.transAxes)
            for s in ax.spines.values(): s.set_color("#303060")
        self.draw()

    def refresh(self, mode, audio, sr, eq_text, auto_freq_max, **kw):
        self.audio = audio; self.sr = sr; self.eq_text = eq_text; self.mode = mode
        self.scan_x = kw.get("scan_x"); self.scan_y = kw.get("scan_y"); self.harm_a = kw.get("harm_a")
        self.base_freq = kw.get("base_freq", 440); self.spg_cmap = kw.get("spg_cmap", "magma")
        self.auto_freq_max = auto_freq_max
        self._draw_eq(); self._draw_wav(); self._draw_spg(); self.cursor_lines.clear(); self.draw()

    def _draw_eq(self):
        ax = self.ax_eq; ax.clear(); ax.set_facecolor("#12122a"); ax.set_title("Equation", color="#ccccee", fontsize=11, fontweight="bold")
        try:
            if self.mode in ["Waveform"]:
                x = np.linspace(0, 2*np.pi, 1000)
                y = MathSonifier()._eval(self.eq_text, {"x": x})
                ax.plot(x, y, color="#00ccff", lw=2); ax.fill_between(x, y, alpha=0.08, color="#00ccff"); ax.axhline(0, color="#303060", lw=.5); ax.set_xlabel("x (one cycle)", color="#8888aa", fontsize=9)
            elif self.mode in ["Scan", "Scale Mapper"]:
                if self.scan_x is not None:
                    ax.plot(self.scan_x, self.scan_y, color="#00ccff", lw=2); ax.fill_between(self.scan_x, self.scan_y, alpha=0.08, color="#00ccff"); ax.axhline(0, color="#303060", lw=.5); ax.set_xlabel("x", color="#8888aa", fontsize=9)
            elif self.mode == "Harmonic":
                if self.harm_a is not None:
                    n = len(self.harm_a); c = plt.cm.plasma(np.linspace(0.15, 0.85, n))
                    ax.bar(np.arange(1, n+1), np.abs(self.harm_a), color=c, edgecolor="none"); ax.set_xlabel("Harmonic #", color="#8888aa", fontsize=9)
            ax.set_ylabel("y", color="#8888aa", fontsize=9)
        except:
            ax.text(0.5, 0.5, "Error plotting", ha="center", va="center", color="#ff5555", transform=ax.transAxes)
        for s in ax.spines.values(): s.set_color("#303060"); ax.tick_params(colors="#8888aa", labelsize=8)

    def _draw_wav(self):
        ax = self.ax_wav; ax.clear(); ax.set_facecolor("#12122a"); ax.set_title("Waveform", color="#ccccee", fontsize=11, fontweight="bold")
        if self.audio is not None and len(self.audio) > 1:
            dur = len(self.audio) / self.sr; t = np.linspace(0, dur, len(self.audio)); step = max(1, len(self.audio) // 6000)
            ax.plot(t[::step], self.audio[::step], color="#00ff88", lw=0.7, alpha=0.9); ax.fill_between(t[::step], self.audio[::step], alpha=0.06, color="#00ff88")
            ax.set_xlim(0, dur); ax.set_ylim(-1.15, 1.15); ax.set_xlabel("Time (s)", color="#8888aa", fontsize=9); ax.set_ylabel("Amplitude", color="#8888aa", fontsize=9)
        for s in ax.spines.values(): s.set_color("#303060"); ax.tick_params(colors="#8888aa", labelsize=8)

    def _draw_spg(self):
        ax = self.ax_spg; ax.clear(); ax.set_facecolor("#12122a"); ax.set_title(f"Spectrogram (Auto-Zoom: {int(self.auto_freq_max)} Hz)", color="#ccccee", fontsize=11, fontweight="bold")
        if self.audio is not None and len(self.audio) > 512:
            npsg = min(2048, len(self.audio) // 4)
            f, t, S = scipy_spectrogram(self.audio, fs=self.sr, nperseg=npsg, noverlap=npsg//2, window="hann")
            Sdb = 10 * np.log10(S + 1e-12)
            ax.pcolormesh(t, f, Sdb, shading="gouraud", cmap=self.spg_cmap, rasterized=True)
            ax.set_ylim(0, min(self.sr / 2, self.auto_freq_max))
            ax.set_xlabel("Time (s)", color="#8888aa", fontsize=9); ax.set_ylabel("Frequency (Hz)", color="#8888aa", fontsize=9)
        for s in ax.spines.values(): s.set_color("#303060"); ax.tick_params(colors="#8888aa", labelsize=8)

    def set_cursor(self, pos_sec):
        for ln in self.cursor_lines: ln.remove()
        self.cursor_lines.clear()
        if self.audio is None: return
        dur = len(self.audio) / self.sr
        if pos_sec < 0 or pos_sec > dur: return
        for ax in (self.ax_wav, self.ax_spg):
            ln = ax.axvline(pos_sec, color="#ff3355", lw=1.4, alpha=0.85); self.cursor_lines.append(ln)
        if self.mode in ["Scan", "Scale Mapper"] and self.scan_x is not None:
            frac = pos_sec / dur; idx = int(frac * (len(self.scan_x) - 1))
            dot, = self.ax_eq.plot(self.scan_x[idx], self.scan_y[idx], "o", color="#ff3355", ms=8, zorder=5); self.cursor_lines.append(dot)
        self.draw_idle()

    def clear_cursor(self):
        for ln in self.cursor_lines: ln.remove()
        self.cursor_lines.clear(); self.draw_idle()


# ── Export Video Dialog ────────────────────────────────────────────
class ExportVideoDialog(QDialog):
    def __init__(self, parent=None, eq_text=""):
        super().__init__(parent); self.setWindowTitle("Video Export Settings"); self.setStyleSheet(parent.styleSheet() if parent else "")
        layout = QFormLayout(self)
        self.le_title = QLineEdit("Math Sonification"); self.le_subtitle = QLineEdit(f"y = {eq_text}")
        layout.addRow("Video Title:", self.le_title); layout.addRow("Subtitle:", self.le_subtitle)
        self.cb_res = QComboBox(); self.cb_res.addItems(["1920x1080 (1080p)", "1280x720 (720p)", "3840x2160 (4K)"]); self.cb_res.setCurrentIndex(0)
        layout.addRow("Resolution:", self.cb_res)
        self.sp_fps = QSpinBox(); self.sp_fps.setRange(15, 60); self.sp_fps.setValue(30); layout.addRow("Frame Rate:", self.sp_fps)
        btns = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel); btns.accepted.connect(self.accept); btns.rejected.connect(self.reject)
        layout.addRow(btns)

    def get_settings(self):
        res_map = {"1920x1080 (1080p)": (1920, 1080), "1280x720 (720p)": (1280, 720), "3840x2160 (4K)": (3840, 2160)}
        return {"title": self.le_title.text(), "subtitle": self.le_subtitle.text(), "resolution": res_map.get(self.cb_res.currentText(), (1920, 1080)), "fps": self.sp_fps.value()}


# ── Main Window ────────────────────────────────────────────────────
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("🔊 Math Equation Sonifier Pro+ (Auto-Zoom & MP4)")
        self.setMinimumSize(1350, 900)

        self.sonifier = MathSonifier()
        self.audio = None; self.sr = 44100; self.mode = "Waveform"
        self.is_playing = False; self.play_start = 0.0; self.play_offset = 0.0
        self.custom_presets = self._load_presets()

        self._build_ui(); self._apply_dark_theme(); self._connect_signals()

        self.timer = QTimer(self); self.timer.setInterval(33); self.timer.timeout.connect(self._tick)
        QShortcut(QKeySequence(Qt.Key_Space), self, self._toggle_play)
        QShortcut(QKeySequence(Qt.Key_Escape), self, self._stop)

    def _load_presets(self):
        if PRESETS_FILE.exists():
            try: return json.loads(PRESETS_FILE.read_text())
            except: return {}
        return {}

    def _save_presets(self): PRESETS_FILE.write_text(json.dumps(self.custom_presets, indent=2))

    def _build_ui(self):
        central = QWidget(); self.setCentralWidget(central)
        root = QVBoxLayout(central); root.setContentsMargins(8,8,8,8); root.setSpacing(6)

        top = QGroupBox("Equation & Parameters"); top.setObjectName("topGroup")
        tl = QGridLayout(top); tl.setSpacing(6)

        tl.addWidget(QLabel("Mode:"), 0, 0)
        self.cb_mode = QComboBox(); self.cb_mode.addItems(["Waveform", "Scan", "Scale Mapper", "Harmonic"])
        self.cb_mode.setToolTip("Selects how the equation is translated to sound")
        tl.addWidget(self.cb_mode, 0, 1)

        tl.addWidget(QLabel("Preset:"), 0, 2)
        self.cb_preset = QComboBox(); self._fill_presets(); tl.addWidget(self.cb_preset, 0, 3)

        self.btn_save_preset = QPushButton("💾 Save"); self.btn_save_preset.setFixedWidth(60)
        self.btn_save_preset.setToolTip("Save current equation as a custom preset")
        tl.addWidget(self.btn_save_preset, 0, 4)

        tl.addWidget(QLabel("Equation:"), 1, 0)
        self.le_eq = QLineEdit("sin(x)"); self.le_eq.setFont(QFont("Consolas", 11))
        self.le_eq.setToolTip("Use x, t, np, sin, cos, exp, etc.")
        tl.addWidget(self.le_eq, 1, 1, 1, 3)
        self.btn_generate = QPushButton("⚡ Generate"); self.btn_generate.setObjectName("accentBtn"); tl.addWidget(self.btn_generate, 1, 4)

        # Waveform/Harmonic Params
        self.lbl_freq = QLabel("Base Freq (Hz):"); tl.addWidget(self.lbl_freq, 2, 0)
        self.sp_freq = QSpinBox(); self.sp_freq.setRange(20, 20000); self.sp_freq.setValue(440); tl.addWidget(self.sp_freq, 2, 1)

        # Scan/Scale Params
        self.lbl_xmin = QLabel("X min:"); tl.addWidget(self.lbl_xmin, 3, 0)
        self.sp_xmin = QDoubleSpinBox(); self.sp_xmin.setRange(-100, 100); self.sp_xmin.setValue(-3); tl.addWidget(self.sp_xmin, 3, 1)
        self.lbl_xmax = QLabel("X max:"); tl.addWidget(self.lbl_xmax, 3, 2)
        self.sp_xmax = QDoubleSpinBox(); self.sp_xmax.setRange(-100, 100); self.sp_xmax.setValue(3); tl.addWidget(self.sp_xmax, 3, 3)

        self.lbl_fmin = QLabel("Freq min:"); tl.addWidget(self.lbl_fmin, 4, 0)
        self.sp_fmin = QSpinBox(); self.sp_fmin.setRange(20, 20000); self.sp_fmin.setValue(200); tl.addWidget(self.sp_fmin, 4, 1)
        self.lbl_fmax = QLabel("Freq max:"); tl.addWidget(self.lbl_fmax, 4, 2)
        self.sp_fmax = QSpinBox(); self.sp_fmax.setRange(20, 20000); self.sp_fmax.setValue(2000); tl.addWidget(self.sp_fmax, 4, 3)

        # Scale Mapper Params
        self.lbl_scale = QLabel("Musical Scale:"); tl.addWidget(self.lbl_scale, 5, 0)
        self.cb_scale = QComboBox(); self.cb_scale.addItems(MUSICAL_SCALES.keys()); tl.addWidget(self.cb_scale, 5, 1)
        self.lbl_base_midi = QLabel("Base MIDI (48=C3):"); tl.addWidget(self.lbl_base_midi, 5, 2)
        self.sp_base_midi = QSpinBox(); self.sp_base_midi.setRange(24, 96); self.sp_base_midi.setValue(48); tl.addWidget(self.sp_base_midi, 5, 3)
        self.lbl_octaves = QLabel("Octaves:"); tl.addWidget(self.lbl_octaves, 6, 0)
        self.sp_octaves = QSpinBox(); self.sp_octaves.setRange(1, 6); self.sp_octaves.setValue(3); tl.addWidget(self.sp_octaves, 6, 1)

        # Harmonic Params
        self.lbl_nharm = QLabel("Harmonics:"); tl.addWidget(self.lbl_nharm, 7, 0)
        self.sp_nharm = QSpinBox(); self.sp_nharm.setRange(2, 64); self.sp_nharm.setValue(20); tl.addWidget(self.sp_nharm, 7, 1)

        # Global Params
        self.lbl_dur = QLabel("Duration (s):"); tl.addWidget(self.lbl_dur, 2, 2)
        self.sp_dur = QDoubleSpinBox(); self.sp_dur.setRange(0.1, 60); self.sp_dur.setValue(5.0); self.sp_dur.setSingleStep(0.5); tl.addWidget(self.sp_dur, 2, 3)

        self.lbl_fadein = QLabel("Fade In (s):"); tl.addWidget(self.lbl_fadein, 7, 2)
        self.sp_fadein = QDoubleSpinBox(); self.sp_fadein.setRange(0, 2); self.sp_fadein.setValue(0.05); self.sp_fadein.setSingleStep(0.01); self.sp_fadein.setDecimals(2); tl.addWidget(self.sp_fadein, 7, 3)
        self.lbl_fadeout = QLabel("Fade Out (s):"); tl.addWidget(self.lbl_fadeout, 8, 2)
        self.sp_fadeout = QDoubleSpinBox(); self.sp_fadeout.setRange(0, 2); self.sp_fadeout.setValue(0.05); self.sp_fadeout.setSingleStep(0.01); self.sp_fadeout.setDecimals(2); tl.addWidget(self.sp_fadeout, 8, 3)

        # Effects
        self.lbl_reverb = QLabel("Reverb Decay:"); tl.addWidget(self.lbl_reverb, 8, 0)
        self.sl_reverb = QSlider(Qt.Horizontal); self.sl_reverb.setRange(0, 90); self.sl_reverb.setValue(30)
        self.sl_reverb.setToolTip("0 = Dry, 90 = Heavy Cave Reverb")
        tl.addWidget(self.sl_reverb, 8, 1)

        # Spectrogram Params
        self.lbl_vol = QLabel("Volume:"); tl.addWidget(self.lbl_vol, 9, 0)
        self.sl_vol = QSlider(Qt.Horizontal); self.sl_vol.setRange(0, 100); self.sl_vol.setValue(70); tl.addWidget(self.sl_vol, 9, 1)
        self.lbl_cmap = QLabel("Spectrogram CMap:"); tl.addWidget(self.lbl_cmap, 9, 2)
        self.cb_cmap = QComboBox(); self.cb_cmap.addItems(["magma", "viridis", "plasma", "inferno", "twilight", "coolwarm"]); tl.addWidget(self.cb_cmap, 9, 3)

        self._update_param_visibility(); root.addWidget(top)

        self.latex_canvas = LatexCanvas(); root.addWidget(self.latex_canvas)
        self.canvas = VizCanvas(); root.addWidget(self.canvas, stretch=1)

        bot = QHBoxLayout()
        self.btn_play = QPushButton("▶  Play"); self.btn_play.setObjectName("playBtn"); self.btn_play.setFixedWidth(100); bot.addWidget(self.btn_play)
        self.btn_stop = QPushButton("■  Stop"); self.btn_stop.setFixedWidth(100); bot.addWidget(self.btn_stop)
        self.cb_loop = QCheckBox("Loop"); bot.addWidget(self.cb_loop)
        self.sl_position = QSlider(Qt.Horizontal); self.sl_position.setRange(0, 1000); bot.addWidget(self.sl_position, stretch=1)
        self.lbl_time = QLabel("0:00.0 / 0:00.0"); self.lbl_time.setFont(QFont("Consolas", 10)); self.lbl_time.setFixedWidth(140); bot.addWidget(self.lbl_time)
        self.btn_export_wav = QPushButton("💾 Export WAV"); bot.addWidget(self.btn_export_wav)
        self.btn_export_video = QPushButton("🎬 Export MP4"); self.btn_export_video.setObjectName("accentBtn"); bot.addWidget(self.btn_export_video)
        self.progress = QProgressBar(); self.progress.setFixedWidth(160); self.progress.setVisible(False); bot.addWidget(self.progress)
        root.addLayout(bot)

    def _fill_presets(self):
        self.cb_preset.clear()
        if self.mode == "Waveform": self.cb_preset.addItems(WAVEFORM_PRESETS.keys())
        elif self.mode == "Scan": self.cb_preset.addItems(SCAN_PRESETS.keys())
        elif self.mode == "Scale Mapper": self.cb_preset.addItems(SCALE_PRESETS.keys())
        else: self.cb_preset.addItems(HARMONIC_PRESETS.keys())
        custom_mode = self.custom_presets.get(self.mode, {})
        if custom_mode: self.cb_preset.insertSeparator(self.cb_preset.count()); self.cb_preset.addItems(custom_mode.keys())

    def _update_param_visibility(self):
        m = self.mode
        self.lbl_freq.setVisible(m in ["Waveform", "Harmonic"]); self.sp_freq.setVisible(m in ["Waveform", "Harmonic"])
        self.lbl_xmin.setVisible(m in ["Scan", "Scale Mapper"]); self.sp_xmin.setVisible(m in ["Scan", "Scale Mapper"])
        self.lbl_xmax.setVisible(m in ["Scan", "Scale Mapper"]); self.sp_xmax.setVisible(m in ["Scan", "Scale Mapper"])
        self.lbl_fmin.setVisible(m == "Scan"); self.sp_fmin.setVisible(m == "Scan")
        self.lbl_fmax.setVisible(m == "Scan"); self.sp_fmax.setVisible(m == "Scan")
        self.lbl_scale.setVisible(m == "Scale Mapper"); self.cb_scale.setVisible(m == "Scale Mapper")
        self.lbl_base_midi.setVisible(m == "Scale Mapper"); self.sp_base_midi.setVisible(m == "Scale Mapper")
        self.lbl_octaves.setVisible(m == "Scale Mapper"); self.sp_octaves.setVisible(m == "Scale Mapper")
        self.lbl_nharm.setVisible(m == "Harmonic"); self.sp_nharm.setVisible(m == "Harmonic")

    def _apply_dark_theme(self):
        self.setStyleSheet("""
            QMainWindow, QWidget { background: #0f0f1a; color: #ccccee; }
            QGroupBox { border: 1px solid #303060; border-radius: 6px; margin-top: 12px; padding-top: 14px; font-weight: bold; color: #aaaacc; }
            QGroupBox::title { subcontrol-origin: margin; left: 12px; padding: 0 6px; }
            QLineEdit { background: #1a1a30; border: 1px solid #404070; border-radius: 4px; padding: 4px 8px; color: #eeeeff; }
            QLineEdit:focus { border-color: #00aaff; }
            QLineEdit#error { border-color: #ff4444; background: #2a1a1a; }
            QComboBox { background: #1a1a30; border: 1px solid #404070; border-radius: 4px; padding: 4px; color: #eeeeff; }
            QComboBox QAbstractItemView { background: #1a1a30; color: #eeeeff; selection-background-color: #00aaff; }
            QSpinBox, QDoubleSpinBox { background: #1a1a30; border: 1px solid #404070; border-radius: 4px; padding: 3px; color: #eeeeff; }
            QSlider::groove:horizontal { height: 6px; background: #303060; border-radius: 3px; }
            QSlider::handle:horizontal { width: 14px; height: 14px; margin: -4px 0; background: #00aaff; border-radius: 7px; }
            QPushButton { background: #252545; border: 1px solid #404070; border-radius: 5px; padding: 6px 14px; color: #ccccee; font-weight: bold; }
            QPushButton:hover { background: #303060; } QPushButton:pressed { background: #1a1a30; }
            QPushButton#accentBtn { background: #0066cc; border-color: #0088ff; color: #ffffff; } QPushButton#accentBtn:hover { background: #0088ff; }
            QPushButton#playBtn { background: #006644; border-color: #00aa66; color: #ffffff; } QPushButton#playBtn:hover { background: #00aa66; }
            QProgressBar { border: 1px solid #404070; border-radius: 4px; background: #1a1a30; text-align: center; color: #ccccee; }
            QProgressBar::chunk { background: #0088ff; border-radius: 3px; }
            QCheckBox { color: #ccccee; spacing: 5px; } QCheckBox::indicator { width: 16px; height: 16px; border: 1px solid #404070; border-radius: 3px; background: #1a1a30; }
            QCheckBox::indicator:checked { background: #00aaff; border-color: #00ccff; }
        """)

    def _connect_signals(self):
        self.cb_mode.currentTextChanged.connect(self._on_mode_changed)
        self.cb_preset.currentTextChanged.connect(self._on_preset_changed)
        self.btn_generate.clicked.connect(self._generate)
        self.btn_play.clicked.connect(self._toggle_play); self.btn_stop.clicked.connect(self._stop)
        self.sl_position.sliderMoved.connect(self._seek)
        self.btn_export_wav.clicked.connect(self._export_wav); self.btn_export_video.clicked.connect(self._export_video)
        self.btn_save_preset.clicked.connect(self._save_preset_flow)
        self.le_eq.textChanged.connect(self._on_eq_changed)

    def _on_eq_changed(self, text):
        self.latex_canvas.set_equation(f"y = {clean_eq_for_latex(text)}")
        self.le_eq.setProperty("error", False); self.le_eq.style().unpolish(self.le_eq); self.le_eq.style().polish(self.le_eq)

    def _on_mode_changed(self, mode):
        self.mode = mode; self._fill_presets(); self._update_param_visibility()
        self._on_preset_changed(self.cb_preset.currentText())

    def _on_preset_changed(self, name):
        if self.mode == "Waveform" and name in WAVEFORM_PRESETS:
            eq, freq = WAVEFORM_PRESETS[name]; self.le_eq.setText(eq); self.sp_freq.setValue(freq)
        elif self.mode == "Scan" and name in SCAN_PRESETS:
            eq, xmin, xmax = SCAN_PRESETS[name]; self.le_eq.setText(eq); self.sp_xmin.setValue(xmin); self.sp_xmax.setValue(xmax)
        elif self.mode == "Scale Mapper" and name in SCALE_PRESETS:
            eq, xmin, xmax = SCALE_PRESETS[name]; self.le_eq.setText(eq); self.sp_xmin.setValue(xmin); self.sp_xmax.setValue(xmax)
        elif self.mode == "Harmonic" and name in HARMONIC_PRESETS:
            eq, nh, bf = HARMONIC_PRESETS[name]; self.le_eq.setText(eq); self.sp_nharm.setValue(nh); self.sp_freq.setValue(bf)
        else:
            custom = self.custom_presets.get(self.mode, {}).get(name)
            if custom: self.le_eq.setText(custom.get("eq", ""))

    def _save_preset_flow(self):
        name, ok = QInputDialog.getText(self, "Save Preset", "Preset Name:")
        if ok and name:
            if self.mode not in self.custom_presets: self.custom_presets[self.mode] = {}
            self.custom_presets[self.mode][name] = {"eq": self.le_eq.text()}
            self._save_presets(); self._fill_presets()

    def _generate(self):
        self._stop()
        self.btn_generate.setEnabled(False); self.btn_generate.setText("⚡ Generating...")
        eq = self.le_eq.text().strip(); dur = self.sp_dur.value(); amp = self.sl_vol.value() / 100.0
        fi = self.sp_fadein.value(); fo = self.sp_fadeout.value(); cmap = self.cb_cmap.currentText()

        params = {
            "freq": self.sp_freq.value(), "dur": dur, "amp": amp, "fi": fi, "fo": fo,
            "xmin": self.sp_xmin.value(), "xmax": self.sp_xmax.value(),
            "fmin": self.sp_fmin.value(), "fmax": self.sp_fmax.value(),
            "nharm": self.sp_nharm.value(), "scale": self.cb_scale.currentText(),
            "base_midi": self.sp_base_midi.value(), "octaves": self.sp_octaves.value(),
            "reverb": self.sl_reverb.value() / 100.0
        }

        self.gen_thread = GenerateThread(self.sonifier, self.mode, eq, params)
        self.gen_thread.finished.connect(self._on_gen_done)
        self.gen_thread.error.connect(self._on_gen_error)
        self.gen_thread.start()

    def _on_gen_error(self, err_msg):
        self.btn_generate.setEnabled(True); self.btn_generate.setText("⚡ Generate")
        self.le_eq.setProperty("error", True); self.le_eq.style().unpolish(self.le_eq); self.le_eq.style().polish(self.le_eq)
        QMessageBox.warning(self, "Equation Error", f"Could not evaluate:\n{err_msg}")

    def _on_gen_done(self, audio, mode, eq, auto_freq_max, extra):
        self.btn_generate.setEnabled(True); self.btn_generate.setText("⚡ Generate")
        cmap = self.cb_cmap.currentText()
        self.canvas.refresh(mode, audio, self.sr, eq, auto_freq_max,
                            scan_x=extra.get("scan_x"),
                            scan_y=extra.get("scan_y"),
                            harm_a=extra.get("harm_a"),
                            base_freq=extra.get("base_freq", 440),
                            spg_cmap=cmap)
        self.audio = audio; self._update_time_label(0, len(audio) / self.sr)
        self.statusBar().showMessage(f"Generated {len(audio)} samples ({len(audio)/self.sr:.1f}s) | Spectrogram Zoom: {int(auto_freq_max)}Hz", 5000)

    # ── playback ──
    def _toggle_play(self):
        if self.audio is None: return
        if self.is_playing: self._stop(); return
        self.is_playing = True; self.btn_play.setText("⏸ Pause")
        data = self.audio[int(self.play_offset * self.sr):]
        self.play_start = time.time() - self.play_offset; sd.play(data, self.sr); self.timer.start()

    def _stop(self):
        self.is_playing = False; sd.stop(); self.timer.stop()
        self.btn_play.setText("▶  Play"); self.play_offset = 0.0
        self.canvas.clear_cursor(); self.sl_position.setValue(0)
        if self.audio is not None: self._update_time_label(0, len(self.audio) / self.sr)

    def _tick(self):
        if not self.is_playing or self.audio is None: return
        dur = len(self.audio) / self.sr; pos = time.time() - self.play_start
        if pos >= dur:
            if self.cb_loop.isChecked(): self.play_offset = 0; self.play_start = time.time(); sd.play(self.audio, self.sr); pos = 0
            else: self._stop(); return
        self.play_offset = pos; self.canvas.set_cursor(pos)
        self.sl_position.blockSignals(True); self.sl_position.setValue(int(1000 * pos / dur)); self.sl_position.blockSignals(False)
        self._update_time_label(pos, dur)

    def _seek(self, val):
        if self.audio is None: return
        dur = len(self.audio) / self.sr; pos = val / 1000.0 * dur; self.play_offset = pos
        if self.is_playing:
            sd.stop(); data = self.audio[int(pos * self.sr):]
            self.play_start = time.time() - pos; sd.play(data, self.sr)
        else: self.canvas.set_cursor(pos); self._update_time_label(pos, dur)

    def _update_time_label(self, pos, dur):
        def fmt(s): return f"{int(s)//60}:{s%60:04.1f}"
        self.lbl_time.setText(f"{fmt(pos)} / {fmt(dur)}")

    # ── export ──
    def _export_wav(self):
        if self.audio is None: QMessageBox.information(self, "Nothing to export", "Generate audio first."); return
        path, _ = QFileDialog.getSaveFileName(self, "Export WAV", "output.wav", "WAV Files (*.wav)")
        if not path: return
        data = (self.audio * 32767).astype(np.int16)
        with wave.open(path, "w") as wf: wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(self.sr); wf.writeframes(data.tobytes())
        self.statusBar().showMessage(f"Exported WAV: {path}", 5000)

    def _export_video(self):
        if self.audio is None: QMessageBox.information(self, "Nothing to export", "Generate audio first."); return
        dialog = ExportVideoDialog(self, self.le_eq.text())
        if dialog.exec() != QDialog.Accepted: return
        settings = dialog.get_settings()
        path, _ = QFileDialog.getSaveFileName(self, "Export Video", "output.mp4", "MP4 Files (*.mp4)")
        if not path: return
        self.progress.setVisible(True); self.progress.setValue(0); self.btn_export_video.setEnabled(False)
        self.export_thread = VideoExportThread(self.canvas, self.audio, self.sr, path, settings, self.le_eq.text())
        self.export_thread.progress.connect(self.progress.setValue)
        self.export_thread.finished.connect(self._on_export_done)
        self.export_thread.start()

    def _on_export_done(self, msg):
        self.progress.setVisible(False); self.btn_export_video.setEnabled(True)
        QMessageBox.information(self, "Export Result", msg)

def main():
    app = QApplication(sys.argv); app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor("#0f0f1a")); pal.setColor(QPalette.WindowText, QColor("#ccccee"))
    pal.setColor(QPalette.Base, QColor("#1a1a30")); pal.setColor(QPalette.AlternateBase, QColor("#252545"))
    pal.setColor(QPalette.ToolTipBase, QColor("#252545")); pal.setColor(QPalette.ToolTipText, QColor("#ccccee"))
    pal.setColor(QPalette.Text, QColor("#ccccee")); pal.setColor(QPalette.Button, QColor("#252545"))
    pal.setColor(QPalette.ButtonText, QColor("#ccccee")); pal.setColor(QPalette.BrightText, QColor("#ff4444"))
    pal.setColor(QPalette.Highlight, QColor("#0088ff")); pal.setColor(QPalette.HighlightedText, QColor("#ffffff"))
    app.setPalette(pal); plt.style.use("dark_background")
    win = MainWindow(); win.show(); sys.exit(app.exec())

if __name__ == "__main__":
    main()