"""
Pytest Suite for Math Equation Sonifier Pro+
=============================================
Tests core math/audio logic, utilities, presets, and UI interactions.
"""
import os
import pytest
import numpy as np
from unittest.mock import patch, MagicMock
from PySide6.QtCore import Qt

# Import classes and functions from the main script
from app import (
    MathSonifier, clean_eq_for_latex, MUSICAL_SCALES,
    WAVEFORM_PRESETS, SCAN_PRESETS, SCALE_PRESETS, HARMONIC_PRESETS,
    MainWindow, ExportVideoDialog, GenerateThread
)

# ── Fixtures ───────────────────────────────────────────────────────

@pytest.fixture
def sonifier():
    """Provides a fresh MathSonifier instance."""
    return MathSonifier(sr=44100)

@pytest.fixture
def main_window(qtbot):
    """Provides a fresh MainWindow instance for UI testing."""
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    return window


# ── 1. Core Math & Audio Logic Tests ───────────────────────────────

class TestMathSonifier:
    def test_eval_basic_math(self, sonifier):
        result = sonifier._eval("x + 1", {"x": np.array([1, 2, 3])})
        np.testing.assert_array_equal(result, np.array([2, 3, 4]))

    def test_eval_numpy_functions(self, sonifier):
        result = sonifier._eval("np.sin(pi/2)", {})
        np.testing.assert_almost_equal(result, 1.0)

    def test_eval_error_handling_inf(self, sonifier):
        # Test division by zero causing inf, which should be replaced with 0.0
        result = sonifier._eval("1/x", {"x": np.array([0.0, 1.0])})
        assert result[0] == 0.0  # 1/0 -> inf -> 0.0
        assert result[1] == 1.0

    def test_waveform_generation(self, sonifier):
        duration = 1.0
        audio, t = sonifier.waveform("sin(x)", base_freq=440, duration=duration)
        assert len(audio) == int(sonifier.sr * duration)
        assert len(t) == len(audio)
        assert np.max(np.abs(audio)) <= 1.0  # Amplitude clamped

    def test_scan_generation(self, sonifier):
        duration = 1.0
        audio, t, sx, sy = sonifier.scan("x**2", x_min=-3, x_max=3, duration=duration)
        assert len(audio) == int(sonifier.sr * duration)
        assert len(sx) == len(audio)
        assert len(sy) == len(audio)
        assert np.max(np.abs(audio)) <= 1.0

    def test_scale_map_generation(self, sonifier):
        duration = 1.0
        audio, t, sx, sy = sonifier.scale_map("sin(x)", x_min=-3, x_max=3, duration=duration, scale_name="Major")
        assert len(audio) == int(sonifier.sr * duration)
        assert np.max(np.abs(audio)) <= 1.0

    def test_harmonic_generation(self, sonifier):
        duration = 1.0
        audio, t, a = sonifier.harmonic("1/x", n_harmonics=10, duration=duration)
        assert len(audio) == int(sonifier.sr * duration)
        assert len(a) == 10  # 10 harmonics
        assert np.max(np.abs(audio)) <= 1.0

    def test_apply_envelope(self, sonifier):
        # Create a constant 1.0 amplitude signal
        audio = np.ones(sonifier.sr)
        audio = MathSonifier.apply_envelope(audio, sonifier.sr, fade_in=0.1, fade_out=0.1)
        
        # Start should be faded in (near 0)
        assert audio[0] < 0.1
        # End should be faded out (near 0)
        assert audio[-1] < 0.1
        # Middle should be untouched (1.0)
        assert audio[sonifier.sr // 2] == 1.0

    def test_apply_reverb(self, sonifier):
        audio = np.zeros(sonifier.sr)
        audio[100] = 1.0  # Click impulse
        
        processed = MathSonifier.apply_reverb(audio, sonifier.sr, decay=0.5, delay_ms=100)
        
        # The reverb should add signal after the delay
        delay_samples = int(sonifier.sr * 100 / 1000)
        assert processed[100 + delay_samples] > 0.0
        # Original peak remains
        assert processed[100] == 1.0 

    def test_calculate_max_freq(self, sonifier):
        # Create a pure 1000Hz sine wave
        t = np.linspace(0, 1, sonifier.sr)
        audio = np.sin(2 * np.pi * 1000 * t)
        
        max_freq = MathSonifier.calculate_max_freq(audio, sonifier.sr)
        # Should detect the 1kHz frequency (with some padding)
        assert 1000 <= max_freq <= 2000


# ── 2. Utility Tests ───────────────────────────────────────────────

class TestUtilities:
    def test_clean_eq_for_latex_basic(self):
        eq = "np.sin(x)**2"
        latex = clean_eq_for_latex(eq)
        assert "np." not in latex
        assert "**" not in latex
        assert r"\sin" in latex
        assert "^" in latex

    def test_clean_eq_for_latex_constants(self):
        eq = "2 * pi * x"
        latex = clean_eq_for_latex(eq)
        assert r"\pi" in latex
        assert r"\times" in latex


# ── 3. Presets Validation Tests ────────────────────────────────────

class TestPresets:
    @pytest.mark.parametrize("name,eq_freq", WAVEFORM_PRESETS.items())
    def test_waveform_presets_valid(self, sonifier, name, eq_freq):
        eq, freq = eq_freq
        # Should not raise exception
        audio, _ = sonifier.waveform(eq, base_freq=freq, duration=0.1)
        assert not np.all(audio == 0) or "0" in eq  # Allow pure zero if intended

    @pytest.mark.parametrize("name,eq_params", SCAN_PRESETS.items())
    def test_scan_presets_valid(self, sonifier, name, eq_params):
        eq, xmin, xmax = eq_params
        audio, _, _, _ = sonifier.scan(eq, x_min=xmin, x_max=xmax, duration=0.1)
        assert len(audio) > 0

    @pytest.mark.parametrize("name,eq_params", SCALE_PRESETS.items())
    def test_scale_presets_valid(self, sonifier, name, eq_params):
        eq, xmin, xmax = eq_params
        for scale_name in MUSICAL_SCALES.keys():
            audio, _, _, _ = sonifier.scale_map(eq, x_min=xmin, x_max=xmax, duration=0.1, scale_name=scale_name)
            assert len(audio) > 0

    @pytest.mark.parametrize("name,eq_params", HARMONIC_PRESETS.items())
    def test_harmonic_presets_valid(self, sonifier, name, eq_params):
        eq, nh, bf = eq_params
        audio, _, _ = sonifier.harmonic(eq, n_harmonics=nh, base_freq=bf, duration=0.1)
        assert len(audio) > 0


# ── 4. UI Interaction Tests ────────────────────────────────────────

class TestUI:
    def test_window_initial_state(self, main_window):
        assert main_window.windowTitle().startswith("🔊")
        assert main_window.audio is None
        assert main_window.mode == "Waveform"

    def test_mode_switching(self, main_window):
        # Default
        assert main_window.lbl_freq.isVisible()
        assert not main_window.lbl_xmin.isVisible()

        # Switch to Scan
        main_window.cb_mode.setCurrentText("Scan")
        assert not main_window.lbl_freq.isVisible()
        assert main_window.lbl_xmin.isVisible()

        # Switch to Scale Mapper
        main_window.cb_mode.setCurrentText("Scale Mapper")
        assert main_window.lbl_scale.isVisible()

        # Switch to Harmonic
        main_window.cb_mode.setCurrentText("Harmonic")
        assert main_window.lbl_nharm.isVisible()

    def test_preset_loading(self, main_window):
        main_window.cb_mode.setCurrentText("Waveform")
        main_window.cb_preset.setCurrentText("Pure Sine")
        assert main_window.le_eq.text() == "sin(x)"
        assert main_window.sp_freq.value() == 440

    def test_equation_input(self, main_window):
        main_window.le_eq.setText("cos(x)")
        # Trigger text changed -> latex update
        assert "cos" in main_window.latex_canvas.ax.texts[0].get_text()

    def test_generate_button(self, main_window, qtbot):
        # Patch the thread to run synchronously for testing
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.le_eq.setText("sin(x)")
            main_window.sp_dur.setValue(0.2)  # Keep it short for speed
            main_window.btn_generate.click()
            
            # Wait a moment for signals
            qtbot.wait(100)
            
            assert main_window.audio is not None
            assert len(main_window.audio) > 0
            assert not main_window.btn_generate.text().startswith("⚡...")

    def test_play_toggle(self, main_window, qtbot):
        # Generate first
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.sp_dur.setValue(0.2)
            main_window.btn_generate.click()
            qtbot.wait(100)

        # Mock sounddevice to avoid actual audio playback
        with patch('app.sd.play') as mock_play, \
             patch('app.sd.stop') as mock_stop:
            
            main_window.btn_play.click()
            assert main_window.is_playing
            assert main_window.btn_play.text() == "⏸ Pause"
            mock_play.assert_called_once()

            main_window.btn_play.click()
            assert not main_window.is_playing
            mock_stop.assert_called_once()

    def test_export_dialog(self, main_window):
        dialog = ExportVideoDialog(main_window, "sin(x)")
        assert dialog.le_subtitle.text() == "y = sin(x)"
        
        settings = dialog.get_settings()
        assert settings['resolution'] == (1920, 1080)
        assert settings['fps'] == 30

    def test_save_preset_flow(self, main_window, qtbot, mocker):
        mocker.patch('PySide6.QtWidgets.QInputDialog.getText', return_value=("MyPreset", True))
        main_window.le_eq.setText("x**2")
        main_window.btn_save_preset.click()
        
        assert "MyPreset" in main_window.custom_presets[main_window.mode]
        assert main_window.custom_presets[main_window.mode]["MyPreset"]["eq"] == "x**2"

# ── 5. Video Export Thread Test ────────────────────────────────────

class TestVideoExport:
    def test_video_export_thread_wav_write(self, main_window, qtbot, tmp_path):
        # Generate fake audio
        main_window.audio = np.sin(np.linspace(0, 2*np.pi, 44100))
        main_window.sr = 44100

        from app import VideoExportThread
        
        thread = VideoExportThread(
            canvas=main_window.canvas,
            audio=main_window.audio,
            sr=main_window.sr,
            out_path=str(tmp_path / "test.mp4"),
            settings={"fps": 10, "resolution": (640, 480), "title": "Test", "subtitle": "y=x"},
            eq_text="x"
        )

        # We just test the wav writer part of the thread for speed
        wav_path = str(tmp_path / "audio.wav")
        thread._write_wav(wav_path)
        assert os.path.exists(wav_path)

# ── 6. Plotting & Visualisation Tests ──────────────────────────────

class TestPlotting:
    """Tests for VizCanvas and LatexCanvas rendering correctness."""

    def test_placeholder_on_init(self, main_window):
        """Canvas should show placeholder text before any generation."""
        canvas = main_window.canvas
        for ax in (canvas.ax_eq, canvas.ax_wav, canvas.ax_spg):
            texts = [t.get_text() for t in ax.texts]
            assert any("Generate" in t for t in texts)

    def test_refresh_populates_canvas_state(self, main_window, qtbot):
        """After generation, canvas should store audio, mode, and equation."""
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.le_eq.setText("sin(x)")
            main_window.sp_dur.setValue(0.2)
            main_window.btn_generate.click()
            qtbot.wait(100)

        canvas = main_window.canvas
        assert canvas.audio is not None
        assert canvas.mode == "Waveform"
        assert canvas.eq_text == "sin(x)"

    # ── Equation axis per mode ──

    def test_draw_eq_waveform_has_line(self, main_window, qtbot):
        """Waveform mode should draw a curve on the equation axis."""
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.le_eq.setText("sin(x)")
            main_window.sp_dur.setValue(0.2)
            main_window.btn_generate.click()
            qtbot.wait(100)

        lines = main_window.canvas.ax_eq.get_lines()
        assert len(lines) > 0

    def test_draw_eq_scan_has_line(self, main_window, qtbot):
        """Scan mode should draw the scanned curve on the equation axis."""
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.cb_mode.setCurrentText("Scan")
            main_window.le_eq.setText("x**2")
            main_window.sp_dur.setValue(0.2)
            main_window.btn_generate.click()
            qtbot.wait(100)

        canvas = main_window.canvas
        assert canvas.scan_x is not None
        assert canvas.scan_y is not None
        assert len(main_window.canvas.ax_eq.get_lines()) > 0

    def test_draw_eq_scale_mapper_has_line(self, main_window, qtbot):
        """Scale Mapper mode should draw the mapped curve on the equation axis."""
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.cb_mode.setCurrentText("Scale Mapper")
            main_window.le_eq.setText("sin(x)")
            main_window.sp_dur.setValue(0.2)
            main_window.btn_generate.click()
            qtbot.wait(100)

        canvas = main_window.canvas
        assert canvas.scan_x is not None
        assert canvas.scan_y is not None

    def test_draw_eq_harmonic_has_bars(self, main_window, qtbot):
        """Harmonic mode should draw bar chart on the equation axis."""
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.cb_mode.setCurrentText("Harmonic")
            main_window.le_eq.setText("1/x")
            main_window.sp_dur.setValue(0.2)
            main_window.btn_generate.click()
            qtbot.wait(100)

        canvas = main_window.canvas
        assert canvas.harm_a is not None
        bars = [p for p in main_window.canvas.ax_eq.patches if hasattr(p, 'get_height')]
        assert len(bars) > 0

    # ── Waveform axis ──

    def test_draw_waveform_has_line(self, main_window, qtbot):
        """Waveform axis should plot the audio signal."""
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.le_eq.setText("sin(x)")
            main_window.sp_dur.setValue(0.2)
            main_window.btn_generate.click()
            qtbot.wait(100)

        lines = main_window.canvas.ax_wav.get_lines()
        assert len(lines) > 0

    def test_draw_waveform_y_lims(self, main_window, qtbot):
        """Waveform axis y-limits should bracket [-1, 1]."""
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.le_eq.setText("sin(x)")
            main_window.sp_dur.setValue(0.2)
            main_window.btn_generate.click()
            qtbot.wait(100)

        ylim = main_window.canvas.ax_wav.get_ylim()
        assert ylim[0] <= -1.0
        assert ylim[1] >= 1.0

    # ── Spectrogram axis ──

    def test_draw_spectrogram_has_content(self, main_window, qtbot):
        """Spectrogram axis should have a pcolormesh after generation."""
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.le_eq.setText("sin(x)")
            main_window.sp_dur.setValue(0.5)
            main_window.btn_generate.click()
            qtbot.wait(100)

        # pcolormesh adds a QuadMesh to ax.collections
        assert len(main_window.canvas.ax_spg.collections) > 0

    def test_spectrogram_auto_zoom_yaxis(self, main_window, qtbot):
        """Spectrogram y-axis should auto-zoom to content, not show full Nyquist."""
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.le_eq.setText("sin(x)")
            main_window.sp_freq.setValue(440)
            main_window.sp_dur.setValue(0.5)
            main_window.btn_generate.click()
            qtbot.wait(100)

        ylim = main_window.canvas.ax_spg.get_ylim()
        # A 440 Hz sine should auto-zoom well below Nyquist (22050 Hz)
        assert ylim[1] < main_window.sr / 2
        assert ylim[1] >= 400  # must still show the fundamental

    def test_spectrogram_title_shows_zoom_freq(self, main_window, qtbot):
        """Spectrogram title should include the auto-zoom frequency."""
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.le_eq.setText("sin(x)")
            main_window.sp_dur.setValue(0.5)
            main_window.btn_generate.click()
            qtbot.wait(100)

        title = main_window.canvas.ax_spg.get_title()
        assert "Auto-Zoom" in title
        assert "Hz" in title

    # ── Cursor ──

    def test_cursor_adds_lines(self, main_window, qtbot):
        """set_cursor should add vertical lines to waveform and spectrogram axes."""
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.le_eq.setText("sin(x)")
            main_window.sp_dur.setValue(0.2)
            main_window.btn_generate.click()
            qtbot.wait(100)

        main_window.canvas.set_cursor(0.1)
        assert len(main_window.canvas.cursor_lines) >= 2

    def test_clear_cursor_removes_lines(self, main_window, qtbot):
        """clear_cursor should remove all cursor lines."""
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.le_eq.setText("sin(x)")
            main_window.sp_dur.setValue(0.2)
            main_window.btn_generate.click()
            qtbot.wait(100)

        main_window.canvas.set_cursor(0.1)
        main_window.canvas.clear_cursor()
        assert len(main_window.canvas.cursor_lines) == 0

    def test_cursor_out_of_range_ignored(self, main_window, qtbot):
        """set_cursor should not draw for positions outside the audio duration."""
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.le_eq.setText("sin(x)")
            main_window.sp_dur.setValue(0.2)
            main_window.btn_generate.click()
            qtbot.wait(100)

        main_window.canvas.set_cursor(-1.0)
        assert len(main_window.canvas.cursor_lines) == 0
        main_window.canvas.set_cursor(999.0)
        assert len(main_window.canvas.cursor_lines) == 0

    def test_cursor_scan_mode_adds_dot(self, main_window, qtbot):
        """Scan/Scale Mapper cursor should add a dot on the equation axis."""
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.cb_mode.setCurrentText("Scan")
            main_window.le_eq.setText("x**2")
            main_window.sp_dur.setValue(0.2)
            main_window.btn_generate.click()
            qtbot.wait(100)

        main_window.canvas.set_cursor(0.1)
        # 2 vlines (wav + spg) + 1 dot on eq = 3
        assert len(main_window.canvas.cursor_lines) >= 3

    # ── LaTeX canvas ──

    def test_latex_canvas_renders_equation(self):
        """LatexCanvas should display the equation string."""
        from app import LatexCanvas
        lc = LatexCanvas()
        lc.set_equation(r"y = \sin(x)")
        texts = [t.get_text() for t in lc.ax.texts]
        assert any(r"\sin" in t for t in texts)

    def test_latex_canvas_clean_eq_conversions(self):
        """clean_eq_for_latex should convert numpy/python syntax to LaTeX."""
        assert r"\sin" in clean_eq_for_latex("sin(x)")
        assert r"\cos" in clean_eq_for_latex("cos(x)")
        assert r"\exp" in clean_eq_for_latex("exp(x)")
        assert r"\log" in clean_eq_for_latex("log(x)")
        assert r"\sqrt" in clean_eq_for_latex("sqrt(x)")
        assert r"\pi" in clean_eq_for_latex("pi")
        assert "^" in clean_eq_for_latex("x**2")
        assert r"\times" in clean_eq_for_latex("2*x")
        assert "np." not in clean_eq_for_latex("np.sin(x)")

    # ── Cmap propagation ──

    def test_cmap_propagated_to_canvas(self, main_window, qtbot):
        """Selected colormap should be stored on the canvas after generation."""
        with patch.object(GenerateThread, 'start', lambda self: self.run()):
            main_window.cb_cmap.setCurrentText("viridis")
            main_window.le_eq.setText("sin(x)")
            main_window.sp_dur.setValue(0.2)
            main_window.btn_generate.click()
            qtbot.wait(100)

        assert main_window.canvas.spg_cmap == "viridis"


# ── 7. Professional Sound Quality Tests ────────────────────────────

class TestProfessionalSound:
    """Tests for audio quality: no clicks, no clipping, proper fades,
    low DC offset, correct spectral content, and reverb safety."""

    # ── No NaN / Inf ──

    @pytest.mark.parametrize("mode_call", [
        lambda s: s.waveform("sin(x)", duration=0.5),
        lambda s: s.scan("x**2", x_min=-3, x_max=3, duration=0.5),
        lambda s: s.scale_map("sin(x)", x_min=-3, x_max=3, duration=0.5, scale_name="Major"),
        lambda s: s.harmonic("1/x", n_harmonics=10, duration=0.5),
    ])
    def test_no_nan_or_inf(self, sonifier, mode_call):
        """Generated audio must never contain NaN or Inf."""
        result = mode_call(sonifier)
        audio = result[0]
        assert not np.any(np.isnan(audio)), "Audio contains NaN"
        assert not np.any(np.isinf(audio)), "Audio contains Inf"

    # ── Amplitude bounds (no clipping) ──

    @pytest.mark.parametrize("name,eq_freq", WAVEFORM_PRESETS.items())
    def test_waveform_amplitude_bounded(self, sonifier, name, eq_freq):
        eq, freq = eq_freq
        audio, _ = sonifier.waveform(eq, base_freq=freq, duration=0.2)
        assert np.max(audio) <= 1.0
        assert np.min(audio) >= -1.0

    @pytest.mark.parametrize("name,eq_params", SCAN_PRESETS.items())
    def test_scan_amplitude_bounded(self, sonifier, name, eq_params):
        eq, xmin, xmax = eq_params
        audio, _, _, _ = sonifier.scan(eq, x_min=xmin, x_max=xmax, duration=0.2)
        assert np.max(audio) <= 1.0
        assert np.min(audio) >= -1.0

    @pytest.mark.parametrize("name,eq_params", SCALE_PRESETS.items())
    def test_scale_amplitude_bounded(self, sonifier, name, eq_params):
        eq, xmin, xmax = eq_params
        for scale_name in MUSICAL_SCALES:
            audio, _, _, _ = sonifier.scale_map(eq, x_min=xmin, x_max=xmax, duration=0.1, scale_name=scale_name)
            assert np.max(audio) <= 1.0, f"Clipped in {name}/{scale_name}"
            assert np.min(audio) >= -1.0

    @pytest.mark.parametrize("name,eq_params", HARMONIC_PRESETS.items())
    def test_harmonic_amplitude_bounded(self, sonifier, name, eq_params):
        eq, nh, bf = eq_params
        audio, _, _ = sonifier.harmonic(eq, n_harmonics=nh, base_freq=bf, duration=0.2)
        assert np.max(audio) <= 1.0
        assert np.min(audio) >= -1.0

    # ── Fade-in / Fade-out (anti-click) ──

    def test_fade_in_starts_near_zero(self, sonifier):
        """First sample must be at/near zero to avoid onset click."""
        audio, _ = sonifier.waveform("sin(x)", duration=1.0, fade_in=0.05)
        assert abs(audio[0]) < 0.01

    def test_fade_out_ends_near_zero(self, sonifier):
        """Last sample must be at/near zero to avoid release click."""
        audio, _ = sonifier.waveform("sin(x)", duration=1.0, fade_out=0.05)
        assert abs(audio[-1]) < 0.01

    def test_fade_in_ramps_up(self, sonifier):
        """Fade-in should produce a smooth ramp from silence."""
        audio, _ = sonifier.waveform("sin(x)", duration=1.0, fade_in=0.05, amp=0.8)
        fi = min(int(0.05 * sonifier.sr), len(audio) // 2)
        # Energy in first half of fade should be less than second half
        first_half_rms = np.sqrt(np.mean(audio[:fi // 2] ** 2))
        second_half_rms = np.sqrt(np.mean(audio[fi // 2:fi] ** 2))
        assert first_half_rms < second_half_rms

    def test_fade_out_ramps_down(self, sonifier):
        """Fade-out should produce a smooth ramp to silence."""
        audio, _ = sonifier.waveform("sin(x)", duration=1.0, fade_out=0.05, amp=0.8)
        fo = min(int(0.05 * sonifier.sr), len(audio) // 2)
        first_half_rms = np.sqrt(np.mean(audio[-fo:-fo // 2] ** 2))
        second_half_rms = np.sqrt(np.mean(audio[-fo // 2:] ** 2))
        assert first_half_rms > second_half_rms

    def test_envelope_handles_short_audio(self, sonifier):
        """Envelope should not crash when audio is shorter than fade times."""
        audio = np.ones(100)  # 100 samples ≈ 2ms — much shorter than 50ms fades
        result = MathSonifier.apply_envelope(audio, sonifier.sr, fade_in=0.05, fade_out=0.05)
        assert len(result) == 100
        assert not np.any(np.isnan(result))
        # Fade times are clamped to half the audio length
        assert abs(result[0]) < abs(result[len(result) // 2])
        assert abs(result[-1]) < abs(result[len(result) // 2])

    # ── DC offset ──

    def test_dc_offset_minimal_waveform(self, sonifier):
        """Professional audio should have negligible DC offset."""
        audio, _ = sonifier.waveform("sin(x)", duration=1.0)
        assert abs(np.mean(audio)) < 0.05

    def test_dc_offset_minimal_harmonic(self, sonifier):
        audio, _, _ = sonifier.harmonic("1/x", n_harmonics=16, duration=1.0)
        assert abs(np.mean(audio)) < 0.05

    def test_dc_offset_minimal_scan(self, sonifier):
        audio, _, _, _ = sonifier.scan("x**2", x_min=-3, x_max=3, duration=1.0)
        assert abs(np.mean(audio)) < 0.05

    # ── Reverb safety ──

    def test_reverb_does_not_clip(self):
        """Reverb normalization must keep output within [-1, 1]."""
        # Constant high signal with heavy reverb — worst case for accumulation
        audio = np.ones(44100) * 0.8
        processed = MathSonifier.apply_reverb(audio, 44100, decay=0.5, delay_ms=80)
        assert np.max(np.abs(processed)) <= 1.0

    def test_reverb_zero_decay_passthrough(self):
        """Decay=0 should return the audio unchanged (dry signal)."""
        audio = np.random.randn(44100) * 0.5
        result = MathSonifier.apply_reverb(audio, 44100, decay=0)
        np.testing.assert_array_equal(result, audio)

    def test_reverb_preserves_original_peak(self):
        """Reverb should not reduce the original signal's peak."""
        audio = np.zeros(44100)
        audio[100] = 1.0  # impulse
        processed = MathSonifier.apply_reverb(audio, 44100, decay=0.3, delay_ms=80)
        assert processed[100] == 1.0

    def test_reverb_adds_audible_tail(self):
        """Reverb should add decaying echoes after the original signal."""
        audio = np.zeros(44100)
        audio[1000] = 1.0  # single impulse
        processed = MathSonifier.apply_reverb(audio, 44100, decay=0.5, delay_ms=50)
        delay_samples = int(44100 * 50 / 1000)
        tail = processed[1000 + delay_samples:1000 + delay_samples * 5]
        assert np.max(np.abs(tail)) > 0.0

    def test_reverb_tail_decays(self):
        """Reverb echoes should decrease in amplitude over time."""
        audio = np.zeros(44100)
        audio[1000] = 1.0
        processed = MathSonifier.apply_reverb(audio, 44100, decay=0.3, delay_ms=50)
        delay_samples = int(44100 * 50 / 1000)
        first_echo = abs(processed[1000 + delay_samples])
        second_echo = abs(processed[1000 + 2 * delay_samples])
        assert first_echo > second_echo

    # ── Spectral correctness ──

    def test_waveform_spectral_purity(self, sonifier):
        """A pure sine waveform should have its dominant energy at the fundamental."""
        freq = 440
        audio, _ = sonifier.waveform("sin(x)", base_freq=freq, duration=1.0, amp=0.7, fade_in=0, fade_out=0)

        fft = np.abs(np.fft.rfft(audio))
        freqs = np.fft.rfftfreq(len(audio), 1 / sonifier.sr)

        peak_idx = np.argmax(fft[1:]) + 1  # skip DC
        peak_freq = freqs[peak_idx]
        assert abs(peak_freq - freq) < 5  # within 5 Hz of 440 Hz

    def test_harmonic_correct_overtones(self, sonifier):
        """Harmonic mode should produce energy at integer multiples of base_freq."""
        base_freq = 220
        audio, _, _ = sonifier.harmonic("1/x", n_harmonics=4, base_freq=base_freq, duration=1.0)

        fft = np.abs(np.fft.rfft(audio))
        freqs = np.fft.rfftfreq(len(audio), 1 / sonifier.sr)
        fft_max = np.max(fft[1:])

        for h in range(1, 5):
            target = base_freq * h
            idx = np.argmin(np.abs(freqs - target))
            local_peak = np.max(fft[max(0, idx - 20):idx + 20])
            assert local_peak > fft_max * 0.01, f"Harmonic {h} ({target}Hz) missing"

    def test_max_freq_detection_pure_tone(self, sonifier):
        """Auto-zoom should detect the highest meaningful frequency."""
        sr = 44100
        t = np.linspace(0, 1, sr)
        audio = np.sin(2 * np.pi * 3000 * t)

        max_f = MathSonifier.calculate_max_freq(audio, sr)
        assert 2500 <= max_f <= 5000

    def test_max_freq_detection_mixed_tones(self, sonifier):
        """Auto-zoom should find the highest of multiple tones."""
        sr = 44100
        t = np.linspace(0, 1, sr)
        audio = np.sin(2 * np.pi * 500 * t) + np.sin(2 * np.pi * 5000 * t)

        max_f = MathSonifier.calculate_max_freq(audio, sr)
        assert max_f >= 4000

    def test_max_freq_silence_returns_default(self):
        """calculate_max_freq should return a sensible default for silence/very short audio."""
        assert MathSonifier.calculate_max_freq(np.zeros(100), 44100) == 2000
        assert MathSonifier.calculate_max_freq(np.zeros(10), 44100) == 2000

    # ── Scan mode smoothness ──

    def test_scan_smooth_no_discontinuities(self, sonifier):
        """Scan mode should produce smooth audio without large sample-to-sample jumps."""
        audio, _, _, _ = sonifier.scan("x", x_min=-3, x_max=3, duration=0.5,
                                        freq_min=200, freq_max=1000)
        diff = np.abs(np.diff(audio))
        # Max sample-to-sample jump should be small (no clicks)
        # For a 1kHz sine at 44100Hz, max diff ≈ 2π×1000/44100 ≈ 0.14
        assert np.max(diff) < 0.5

    def test_scan_sweep_covers_range(self, sonifier):
        """Scan mode should produce non-silent audio across the frequency range."""
        audio, _, _, _ = sonifier.scan("x**2", x_min=-3, x_max=3, duration=0.5,
                                        freq_min=200, freq_max=2000)
        rms = np.sqrt(np.mean(audio ** 2))
        assert rms > 0.01  # Not silence

    # ── Scale Mapper musicality ──

    def test_scale_map_produces_audible_signal(self, sonifier):
        """Scale Mapper should produce non-silent audio for valid input."""
        audio, _, _, _ = sonifier.scale_map("sin(x)", x_min=-3, x_max=3,
                                             duration=0.5, scale_name="Major")
        assert np.max(np.abs(audio)) > 0.01

    @pytest.mark.parametrize("scale_name", MUSICAL_SCALES.keys())
    def test_scale_map_all_scales_audible(self, sonifier, scale_name):
        """Every musical scale should produce audible, non-clipping output."""
        audio, _, _, _ = sonifier.scale_map("sin(x)", x_min=-3, x_max=3,
                                             duration=0.3, scale_name=scale_name)
        assert np.max(np.abs(audio)) <= 1.0
        assert np.max(np.abs(audio)) > 0.01

    # ── Harmonic normalisation ──

    def test_harmonic_amplitudes_normalised(self, sonifier):
        """Harmonic amplitudes should be normalised so max |a| = 1 (or 0 if all zero)."""
        _, _, a = sonifier.harmonic("1/x", n_harmonics=10, base_freq=110, duration=0.1)
        if np.max(np.abs(a)) > 0:
            assert abs(np.max(np.abs(a)) - 1.0) < 1e-10

    def test_harmonic_output_normalised(self, sonifier):
        """Harmonic output audio peak should match the requested amplitude."""
        amp = 0.6
        audio, _, _ = sonifier.harmonic("1/x", n_harmonics=8, base_freq=110,
                                         duration=1.0, amp=amp, fade_in=0, fade_out=0)
        # Allow small tolerance for the normalization step
        assert np.max(np.abs(audio)) <= amp + 0.01