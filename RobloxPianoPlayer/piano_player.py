"""
Roblox Piano Auto-Player

Plays MIDI or MP3 files as keyboard inputs for Roblox piano.
MIDI is recommended for accuracy. MP3 uses pitch detection (monophonic only).

Usage:
    python piano_player.py                         # auto-detect file in folder
    python piano_player.py song.mid                # play a MIDI file
    python piano_player.py song.mp3 --speed 1.0    # play an MP3 file
"""

import argparse
import glob
import os
import sys
import time

import numpy as np
from pynput.keyboard import Controller, Key, Listener


# ---------------------------------------------------------------------------
# MIDI note -> keyboard key mapping (Roblox Virtual Piano layout)
# Covers C2 (MIDI 36) through C7 (MIDI 96) = 61 keys
# ---------------------------------------------------------------------------

WHITE_KEYS = list("1234567890qwertyuiopasdfghjklzxcvbnm")

BLACK_KEYS = [
    '1', '2',           # C#2, D#2
    '4', '5', '6',      # F#2, G#2, A#2
    '8', '9',           # C#3, D#3
    'q', 'w', 'e',      # F#3, G#3, A#3
    't', 'y',           # C#4, D#4
    'i', 'o', 'p',      # F#4, G#4, A#4
    's', 'd',           # C#5, D#5
    'g', 'h', 'j',      # F#5, G#5, A#5
    'l', 'z',           # C#6, D#6
    'c', 'v', 'b',      # F#6, G#6, A#6
]

def _build_midi_map():
    """Build a dict: MIDI note number -> (key_char, needs_shift)."""
    mapping = {}
    white_idx = 0
    black_idx = 0
    black_semitones = {1, 3, 6, 8, 10}

    for midi in range(36, 97):
        semitone = midi % 12
        if semitone in black_semitones:
            if black_idx < len(BLACK_KEYS):
                mapping[midi] = (BLACK_KEYS[black_idx], True)
                black_idx += 1
        else:
            if white_idx < len(WHITE_KEYS):
                mapping[midi] = (WHITE_KEYS[white_idx], False)
                white_idx += 1

    return mapping

MIDI_TO_KEY = _build_midi_map()

# Note names for display (used when librosa isn't loaded)
NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']

def midi_to_note_name(midi_note):
    """Convert MIDI note number to note name like C4, F#5."""
    octave = (midi_note // 12) - 1
    name = NOTE_NAMES[midi_note % 12]
    return f"{name}{octave}"


# ---------------------------------------------------------------------------
# MIDI file analysis
# ---------------------------------------------------------------------------

def _lenient_midi_load(mido, filepath):
    """Load a MIDI file leniently, recovering partial data from corrupt files."""
    import struct
    with open(filepath, 'rb') as f:
        header = f.read(14)
        if header[:4] != b'MThd':
            raise ValueError("Not a valid MIDI file")
        fmt = struct.unpack('>H', header[8:10])[0]
        num_tracks = struct.unpack('>H', header[10:12])[0]
        ticks = struct.unpack('>H', header[12:14])[0]

    mid = mido.MidiFile(ticks_per_beat=ticks)

    with open(filepath, 'rb') as f:
        f.read(14)  # skip header
        for i in range(num_tracks):
            try:
                # Read track header
                chunk_id = f.read(4)
                if chunk_id != b'MTrk':
                    break
                chunk_len = struct.unpack('>I', f.read(4))[0]
                track_data = f.read(chunk_len)
                # Parse track from bytes
                import io
                track_file = io.BytesIO(b'MTrk' + struct.pack('>I', chunk_len) + track_data)
                from mido.midifiles.midifiles import read_track
                track = read_track(track_file, debug=False, clip=True)
                mid.tracks.append(track)
            except (EOFError, OSError):
                print(f"  Track {i}: truncated, skipping rest")
                break

    print(f"  Recovered {len(mid.tracks)} track(s)")
    return mid


def analyze_midi(filepath):
    """Parse a MIDI file and extract note events.

    Returns a list of (midi_note, start_time_sec, duration_sec).
    """
    try:
        import mido
    except ImportError:
        print("ERROR: 'mido' package required for MIDI files.")
        print("  Install it: pip install mido")
        sys.exit(1)

    print(f"Loading MIDI: {filepath}")
    try:
        mid = mido.MidiFile(filepath, clip=True)
    except (EOFError, OSError) as e:
        print(f"  Warning: MIDI file has issues ({e}), trying lenient parse...")
        mid = _lenient_midi_load(mido, filepath)

    print(f"  Tracks: {len(mid.tracks)}  Ticks/beat: {mid.ticks_per_beat}")

    events = []
    tempo = 500000  # default 120 BPM

    for track_idx, track in enumerate(mid.tracks):
        abs_time = 0.0
        active_notes = {}

        for msg in track:
            abs_time += mido.tick2second(msg.time, mid.ticks_per_beat, tempo)

            if msg.type == 'set_tempo':
                tempo = msg.tempo

            if msg.type == 'note_on' and msg.velocity > 0:
                active_notes[msg.note] = abs_time
            elif msg.type == 'note_off' or (msg.type == 'note_on' and msg.velocity == 0):
                if msg.note in active_notes:
                    start = active_notes.pop(msg.note)
                    duration = abs_time - start
                    if 36 <= msg.note <= 96:
                        events.append((msg.note, start, duration))

    # Sort by start time
    events.sort(key=lambda e: e[1])
    print(f"  Extracted {len(events)} note events")
    return events


# ---------------------------------------------------------------------------
# MP3 audio analysis (fallback)
# ---------------------------------------------------------------------------

def analyze_audio(filepath, hop_length=512, sr=22050):
    """Load an MP3 and detect pitched note events.

    Returns a list of (midi_note, start_time_sec, duration_sec).
    """
    try:
        import librosa
    except ImportError:
        print("ERROR: 'librosa' package required for MP3 files.")
        print("  Install it: pip install librosa")
        sys.exit(1)

    print(f"Loading MP3: {filepath}")
    y, sr = librosa.load(filepath, sr=sr, mono=True)
    duration = librosa.get_duration(y=y, sr=sr)
    print(f"  Duration: {duration:.1f}s  Sample rate: {sr}")

    print("Detecting pitches (this may take a moment)...")
    f0, voiced_flag, voiced_prob = librosa.pyin(
        y,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C7'),
        sr=sr,
        hop_length=hop_length,
    )

    times = librosa.times_like(f0, sr=sr, hop_length=hop_length)

    midi_notes = np.full_like(f0, fill_value=-1, dtype=int)
    valid = ~np.isnan(f0) & voiced_flag
    midi_notes[valid] = np.round(librosa.hz_to_midi(f0[valid])).astype(int)
    midi_notes[(midi_notes < 36) | (midi_notes > 96)] = -1

    events = []
    current_note = -1
    start_time = 0.0

    for i, note in enumerate(midi_notes):
        if note != current_note:
            if current_note >= 0:
                events.append((current_note, start_time, times[i] - start_time))
            current_note = note
            start_time = times[i]

    if current_note >= 0:
        events.append((current_note, start_time, times[-1] - start_time))

    print(f"  Detected {len(events)} note events")
    return events


# ---------------------------------------------------------------------------
# Playback
# ---------------------------------------------------------------------------

def press_key(keyboard, midi_note):
    """Press the keyboard key corresponding to a MIDI note."""
    if midi_note not in MIDI_TO_KEY:
        return
    key_char, needs_shift = MIDI_TO_KEY[midi_note]
    if needs_shift:
        keyboard.press(Key.shift)
        keyboard.press(key_char)
        keyboard.release(key_char)
        keyboard.release(Key.shift)
    else:
        keyboard.press(key_char)
        keyboard.release(key_char)


stop_playing = False

def _on_press(key):
    global stop_playing
    if key == Key.esc:
        stop_playing = True
        return False  # stop listener


def play_events(events, speed=1.0, delay=5):
    """Play note events by simulating keyboard input."""
    global stop_playing
    stop_playing = False
    keyboard = Controller()

    # Listen for Escape to stop
    listener = Listener(on_press=_on_press)
    listener.start()

    print(f"\nStarting in {delay} seconds — switch to Roblox now! (press Esc to stop)")
    for i in range(delay, 0, -1):
        if stop_playing:
            print("\n  Stopped!")
            listener.stop()
            return
        print(f"  {i}...")
        time.sleep(1)
    print("  Playing!\n")

    if not events:
        print("No notes detected.")
        listener.stop()
        return

    start_real = time.perf_counter()
    start_song = events[0][1]

    for midi_note, note_time, note_dur in events:
        if stop_playing:
            break

        target_real = start_real + (note_time - start_song) / speed
        now = time.perf_counter()
        wait = target_real - now
        if wait > 0:
            time.sleep(wait)

        if stop_playing:
            break

        note_name = midi_to_note_name(midi_note)
        key_info = MIDI_TO_KEY.get(midi_note, ('?', False))
        display = f"Shift+{key_info[0]}" if key_info[1] else key_info[0]
        print(f"  {note_name:>4s} -> [{display}]")

        press_key(keyboard, midi_note)

    listener.stop()

    if stop_playing:
        print("\n  Stopped by Esc!")
        return

    elapsed = time.perf_counter() - start_real
    print(f"\nDone! Played {len(events)} notes in {elapsed:.1f}s")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

SUPPORTED_EXTS = ('.mid', '.midi', '.mp3')

def find_file_in_songs_dir():
    """Find a playable file in the songs/ folder."""
    script_dir = os.path.dirname(os.path.abspath(__file__))
    songs_dir = os.path.join(script_dir, "songs")
    os.makedirs(songs_dir, exist_ok=True)
    files = []
    for ext in SUPPORTED_EXTS:
        files.extend(glob.glob(os.path.join(songs_dir, f"*{ext}")))
    if not files:
        return None
    # Prefer MIDI over MP3
    midi_files = [f for f in files if f.lower().endswith(('.mid', '.midi'))]
    mp3_files = [f for f in files if f.lower().endswith('.mp3')]
    ordered = midi_files + mp3_files
    if len(ordered) == 1:
        print(f"Auto-detected: {os.path.basename(ordered[0])}")
        return ordered[0]
    print("Multiple files found:")
    for i, path in enumerate(ordered, 1):
        tag = "[MIDI]" if path in midi_files else "[MP3]"
        print(f"  {i}. {tag} {os.path.basename(path)}")
    choice = input("Pick a number: ").strip()
    try:
        return ordered[int(choice) - 1]
    except (ValueError, IndexError):
        print("Invalid choice.")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(
        description="Roblox Piano Auto-Player (MIDI or MP3)"
    )
    parser.add_argument(
        "file", nargs="?", default=None,
        help="Path to a MIDI or MP3 file (auto-detects if omitted)"
    )
    parser.add_argument(
        "--speed", type=float, default=1.0,
        help="Playback speed multiplier (default: 1.0)"
    )
    parser.add_argument(
        "--delay", type=int, default=5,
        help="Seconds to wait before playing (default: 5)"
    )
    args = parser.parse_args()

    filepath = args.file or find_file_in_songs_dir()
    if not filepath:
        print("No MIDI or MP3 file found. Place one in the 'songs' folder or pass a path.")
        sys.exit(1)

    ext = os.path.splitext(filepath)[1].lower()
    if ext in ('.mid', '.midi'):
        events = analyze_midi(filepath)
    elif ext == '.mp3':
        events = analyze_audio(filepath)
    else:
        print(f"Unsupported file type: {ext}")
        sys.exit(1)

    play_events(events, speed=args.speed, delay=args.delay)


if __name__ == "__main__":
    main()
