#!/usr/bin/env python3
"""
Voice Activity Detection (VAD) Script for Podcast Editing
Uses Silero VAD (or alternatives) to detect speech segments.
Outputs Adobe Premiere Pro native XML (XMEML format).
"""

import argparse
import os
import uuid
import json
from pathlib import Path
from dataclasses import dataclass
from typing import List, Optional, Tuple
import xml.etree.ElementTree as ET
from xml.dom import minidom

# Audio processing
import numpy as np

# Check for torch and silero-vad availability
try:
    import torch
    import torchaudio
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False

try:
    from silero_vad import load_silero_vad, read_audio, get_speech_timestamps
    SILERO_AVAILABLE = True
except ImportError:
    SILERO_AVAILABLE = False


@dataclass
class AudioSegment:
    """Represents a segment of audio with start/end times and speech status."""
    start: float  # seconds
    end: float    # seconds
    is_speech: bool

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass
class AudioFile:
    """Represents an audio file with its properties and segments."""
    path: str
    name: str
    sample_rate: int
    duration: float  # seconds
    channels: int
    segments: List[AudioSegment]


def check_dependencies():
    """Check if required dependencies are installed."""
    missing = []

    if not TORCH_AVAILABLE:
        missing.append("torch and torchaudio")

    if not SILERO_AVAILABLE:
        missing.append("silero-vad")

    if missing:
        print("Missing dependencies:")
        for dep in missing:
            print(f"  - {dep}")
        print("\nInstall with:")
        print("  pip install torch torchaudio silero-vad")
        return False

    return True


def load_audio_file(file_path: str, target_sr: int = 16000) -> Tuple[torch.Tensor, int, int, float]:
    """
    Load an audio file and resample to target sample rate.
    Uses standard wave module to avoid torchaudio backend issues.

    Returns:
        Tuple of (audio_tensor, original_sample_rate, n_channels, duration_seconds)
    """
    import wave

    # Load WAV file using standard library
    with wave.open(file_path, 'rb') as wav:
        sample_rate = wav.getframerate()
        n_channels = wav.getnchannels()
        n_frames = wav.getnframes()
        sample_width = wav.getsampwidth()
        raw_data = wav.readframes(n_frames)

    # Convert bytes to numpy array based on sample width
    if sample_width == 1:
        dtype = np.uint8
        samples = np.frombuffer(raw_data, dtype=dtype).astype(np.float32)
        samples = (samples - 128) / 128.0
    elif sample_width == 2:
        dtype = np.int16
        samples = np.frombuffer(raw_data, dtype=dtype).astype(np.float32)
        samples = samples / 32768.0
    elif sample_width == 4:
        dtype = np.int32
        samples = np.frombuffer(raw_data, dtype=dtype).astype(np.float32)
        samples = samples / 2147483648.0
    else:
        raise ValueError(f"Unsupported sample width: {sample_width}")

    # Reshape if stereo and convert to mono
    if n_channels > 1:
        samples = samples.reshape(-1, n_channels)
        samples = samples.mean(axis=1)

    original_sr = sample_rate
    duration = len(samples) / sample_rate

    # Convert to torch tensor
    waveform = torch.from_numpy(samples)

    # Resample if necessary
    if sample_rate != target_sr:
        resampler = torchaudio.transforms.Resample(sample_rate, target_sr)
        waveform = resampler(waveform.unsqueeze(0)).squeeze(0)

    return waveform, original_sr, n_channels, duration


def detect_speech_silero(audio_tensor: torch.Tensor,
                          sample_rate: int = 16000,
                          threshold: float = 0.5,
                          min_speech_duration_ms: int = 250,
                          min_silence_duration_ms: int = 100,
                          speech_pad_ms: int = 30,
                          use_onnx: bool = True) -> List[dict]:
    """
    Detect speech segments using Silero VAD.

    Args:
        audio_tensor: Audio tensor (1D, normalized)
        sample_rate: Sample rate (must be 8000 or 16000)
        threshold: Speech probability threshold (0.0 to 1.0)
        min_speech_duration_ms: Minimum speech duration in milliseconds
        min_silence_duration_ms: Minimum silence duration for splitting
        speech_pad_ms: Padding around speech segments
        use_onnx: Use ONNX model (faster) instead of JIT

    Returns:
        List of dictionaries with 'start' and 'end' keys (in seconds)
    """
    # Load model
    model = load_silero_vad(onnx=use_onnx)

    # Get speech timestamps
    speech_timestamps = get_speech_timestamps(
        audio_tensor,
        model,
        threshold=threshold,
        sampling_rate=sample_rate,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        speech_pad_ms=speech_pad_ms,
        return_seconds=True
    )

    return speech_timestamps


def speech_timestamps_to_segments(speech_timestamps: List[dict],
                                   total_duration: float,
                                   min_segment_duration: float = 0.1) -> List[AudioSegment]:
    """
    Convert speech timestamps to a complete list of segments including silence.

    Args:
        speech_timestamps: List of {'start': float, 'end': float} for speech
        total_duration: Total audio duration in seconds
        min_segment_duration: Minimum segment duration to include

    Returns:
        List of AudioSegment objects covering the entire audio
    """
    if not speech_timestamps:
        # No speech detected - entire file is silence
        return [AudioSegment(0, total_duration, False)]

    segments = []
    current_time = 0.0

    for ts in speech_timestamps:
        speech_start = ts['start']
        speech_end = ts['end']

        # Add silence segment before speech (if any)
        if speech_start > current_time:
            silence_duration = speech_start - current_time
            if silence_duration >= min_segment_duration:
                segments.append(AudioSegment(current_time, speech_start, False))

        # Add speech segment
        speech_duration = speech_end - speech_start
        if speech_duration >= min_segment_duration:
            segments.append(AudioSegment(speech_start, speech_end, True))

        current_time = speech_end

    # Add final silence segment (if any)
    if current_time < total_duration:
        silence_duration = total_duration - current_time
        if silence_duration >= min_segment_duration:
            segments.append(AudioSegment(current_time, total_duration, False))

    return segments


def analyze_audio_file(file_path: str,
                       threshold: float = 0.5,
                       min_speech_duration_ms: int = 250,
                       min_silence_duration_ms: int = 100,
                       speech_pad_ms: int = 30,
                       use_onnx: bool = True) -> AudioFile:
    """
    Analyze an audio file using Silero VAD.
    """
    path = Path(file_path)

    print(f"  Loading audio...")
    audio_tensor, original_sr, n_channels, duration = load_audio_file(file_path)

    print(f"  Running VAD analysis (threshold={threshold})...")
    speech_timestamps = detect_speech_silero(
        audio_tensor,
        sample_rate=16000,  # Silero expects 16kHz
        threshold=threshold,
        min_speech_duration_ms=min_speech_duration_ms,
        min_silence_duration_ms=min_silence_duration_ms,
        speech_pad_ms=speech_pad_ms,
        use_onnx=use_onnx
    )

    print(f"  Found {len(speech_timestamps)} speech segments")

    # Convert to segment list
    segments = speech_timestamps_to_segments(speech_timestamps, duration)

    return AudioFile(
        path=str(path.absolute()),
        name=path.stem,
        sample_rate=original_sr,
        duration=duration,
        channels=n_channels,
        segments=segments
    )


def seconds_to_frames(seconds: float, timebase: int = 30) -> int:
    """Convert seconds to frame count."""
    return int(round(seconds * timebase))


def generate_premiere_xml(audio_files: List[AudioFile], output_path: str,
                          sequence_name: str = "Podcast Edit (VAD)",
                          timebase: int = 30) -> None:
    """
    Generate Adobe Premiere Pro native XML (XMEML format).

    - Rose color: Silence segments (RGB: 255, 102, 153)
    - Iris color: Speech segments (RGB: 115, 102, 255)
    """
    # Color definitions (RGB)
    ROSE_COLOR = (255, 102, 153)   # Pink - for silence
    IRIS_COLOR = (115, 102, 255)   # Purple - for speech

    # Find the maximum duration across all files
    max_duration = max(af.duration for af in audio_files)
    max_frames = seconds_to_frames(max_duration, timebase)

    # Create root element
    xmeml = ET.Element('xmeml', version='5')

    # Project
    project = ET.SubElement(xmeml, 'project')
    ET.SubElement(project, 'name').text = 'Podcast Project'

    # Children element containing the sequence
    children = ET.SubElement(project, 'children')

    # Sequence
    sequence = ET.SubElement(children, 'sequence')
    ET.SubElement(sequence, 'name').text = sequence_name
    ET.SubElement(sequence, 'duration').text = str(max_frames)

    # Rate
    rate = ET.SubElement(sequence, 'rate')
    ET.SubElement(rate, 'timebase').text = str(timebase)
    ET.SubElement(rate, 'ntsc').text = 'FALSE'

    # Timecode
    timecode = ET.SubElement(sequence, 'timecode')
    tc_rate = ET.SubElement(timecode, 'rate')
    ET.SubElement(tc_rate, 'timebase').text = str(timebase)
    ET.SubElement(tc_rate, 'ntsc').text = 'FALSE'
    ET.SubElement(timecode, 'string').text = '00:00:00:00'
    ET.SubElement(timecode, 'frame').text = '0'
    ET.SubElement(timecode, 'displayformat').text = 'NDF'

    # Media section
    media = ET.SubElement(sequence, 'media')

    # Audio section
    audio = ET.SubElement(media, 'audio')
    ET.SubElement(audio, 'numOutputChannels').text = '2'

    # Format for audio
    audio_format = ET.SubElement(audio, 'format')
    sample_chars = ET.SubElement(audio_format, 'samplecharacteristics')
    ET.SubElement(sample_chars, 'depth').text = '16'
    ET.SubElement(sample_chars, 'samplerate').text = str(max(af.sample_rate for af in audio_files))

    # Track ID counter for file references
    file_id_counter = 1

    # Create audio tracks for each input file
    for track_idx, af in enumerate(audio_files):
        track = ET.SubElement(audio, 'track')
        ET.SubElement(track, 'enabled').text = 'TRUE'
        ET.SubElement(track, 'locked').text = 'FALSE'

        # Create clip items for each segment
        for seg_idx, seg in enumerate(af.segments):
            # Calculate frame positions
            start_frame = seconds_to_frames(seg.start, timebase)
            end_frame = seconds_to_frames(seg.end, timebase)
            duration_frames = end_frame - start_frame

            # Source in/out points (in the source file)
            in_frame = seconds_to_frames(seg.start, timebase)
            out_frame = seconds_to_frames(seg.end, timebase)

            # Determine color based on segment type
            color_name = "Iris" if seg.is_speech else "Rose"
            color_rgb = IRIS_COLOR if seg.is_speech else ROSE_COLOR

            # Create clipitem
            clipitem = ET.SubElement(track, 'clipitem', id=f'clipitem-{track_idx+1}-{seg_idx+1}')
            ET.SubElement(clipitem, 'name').text = f'{af.name} - {color_name}'
            ET.SubElement(clipitem, 'enabled').text = 'TRUE'
            ET.SubElement(clipitem, 'duration').text = str(seconds_to_frames(af.duration, timebase))
            ET.SubElement(clipitem, 'start').text = str(start_frame)
            ET.SubElement(clipitem, 'end').text = str(end_frame)
            ET.SubElement(clipitem, 'in').text = str(in_frame)
            ET.SubElement(clipitem, 'out').text = str(out_frame)

            # Rate for clip
            clip_rate = ET.SubElement(clipitem, 'rate')
            ET.SubElement(clip_rate, 'timebase').text = str(timebase)
            ET.SubElement(clip_rate, 'ntsc').text = 'FALSE'

            # File reference
            file_elem = ET.SubElement(clipitem, 'file', id=f'file-{file_id_counter}')
            ET.SubElement(file_elem, 'name').text = af.name
            ET.SubElement(file_elem, 'pathurl').text = Path(af.path).as_uri()

            # File rate
            file_rate = ET.SubElement(file_elem, 'rate')
            ET.SubElement(file_rate, 'timebase').text = str(timebase)
            ET.SubElement(file_rate, 'ntsc').text = 'FALSE'

            ET.SubElement(file_elem, 'duration').text = str(seconds_to_frames(af.duration, timebase))

            # Media info for file
            file_media = ET.SubElement(file_elem, 'media')
            file_audio = ET.SubElement(file_media, 'audio')
            file_sample = ET.SubElement(file_audio, 'samplecharacteristics')
            ET.SubElement(file_sample, 'depth').text = '16'
            ET.SubElement(file_sample, 'samplerate').text = str(af.sample_rate)

            # Audio channel info
            channelcount = ET.SubElement(file_audio, 'channelcount').text = str(af.channels)

            # Source track
            sourcetrack = ET.SubElement(clipitem, 'sourcetrack')
            ET.SubElement(sourcetrack, 'mediatype').text = 'audio'
            ET.SubElement(sourcetrack, 'trackindex').text = '1'

            # Add marker with color
            marker = ET.SubElement(clipitem, 'marker')
            ET.SubElement(marker, 'name').text = f'{color_name} - {"Speech" if seg.is_speech else "Silence"}'
            ET.SubElement(marker, 'comment').text = f'{color_name} segment: {seg.start:.2f}s - {seg.end:.2f}s'
            ET.SubElement(marker, 'in').text = str(in_frame)
            ET.SubElement(marker, 'out').text = '-1'

            # Color element
            color = ET.SubElement(marker, 'color')
            ET.SubElement(color, 'red').text = str(color_rgb[0])
            ET.SubElement(color, 'green').text = str(color_rgb[1])
            ET.SubElement(color, 'blue').text = str(color_rgb[2])

            # Labels for clip color
            labels = ET.SubElement(clipitem, 'labels')
            ET.SubElement(labels, 'label2').text = color_name

        file_id_counter += 1

    # Pretty print XML
    xml_string = ET.tostring(xmeml, encoding='unicode')
    dom = minidom.parseString(xml_string)
    pretty_xml = dom.toprettyxml(indent='  ')

    # Remove extra blank lines
    lines = [line for line in pretty_xml.split('\n') if line.strip()]
    pretty_xml = '\n'.join(lines)

    # Write to file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write('<?xml version="1.0" encoding="UTF-8"?>\n')
        f.write('<!DOCTYPE xmeml>\n')
        # Write without the XML declaration from minidom
        f.write('\n'.join(pretty_xml.split('\n')[1:]))

    print(f"\nGenerated Premiere Pro XML: {output_path}")


def export_timestamps_json(audio_files: List[AudioFile], output_path: str) -> None:
    """Export speech timestamps to JSON for debugging/analysis."""
    data = {}
    for af in audio_files:
        data[af.name] = {
            'path': af.path,
            'duration': af.duration,
            'sample_rate': af.sample_rate,
            'segments': [
                {
                    'start': seg.start,
                    'end': seg.end,
                    'duration': seg.duration,
                    'is_speech': seg.is_speech
                }
                for seg in af.segments
            ]
        }

    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2)

    print(f"Exported timestamps to: {output_path}")


def print_analysis_summary(audio_files: List[AudioFile]) -> None:
    """Print a summary of the analysis results."""
    print("\n" + "=" * 60)
    print("VAD ANALYSIS SUMMARY")
    print("=" * 60)

    for af in audio_files:
        speech_duration = sum(s.duration for s in af.segments if s.is_speech)
        silence_duration = sum(s.duration for s in af.segments if not s.is_speech)
        speech_pct = (speech_duration / af.duration) * 100 if af.duration > 0 else 0

        print(f"\n{af.name}")
        print(f"  Path: {af.path}")
        print(f"  Duration: {af.duration:.2f}s ({af.duration/60:.1f} min)")
        print(f"  Sample Rate: {af.sample_rate} Hz")
        print(f"  Speech: {speech_duration:.2f}s ({speech_pct:.1f}%)")
        print(f"  Silence: {silence_duration:.2f}s ({100-speech_pct:.1f}%)")
        print(f"  Segments: {len(af.segments)} ({sum(1 for s in af.segments if s.is_speech)} speech, "
              f"{sum(1 for s in af.segments if not s.is_speech)} silence)")

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='Detect speech using Silero VAD and generate Premiere Pro XML',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s audio1.wav audio2.wav -o podcast_vad.xml
  %(prog)s *.wav --threshold 0.6 --min-speech 500
  %(prog)s interview.wav --export-json timestamps.json

VAD Parameters:
  --threshold: Higher = stricter speech detection (default: 0.5)
  --min-speech: Minimum speech duration in ms (default: 250)
  --min-silence: Minimum silence for splitting in ms (default: 100)
  --speech-pad: Padding around speech in ms (default: 30)

Segment Labels:
  - Rose (pink): Silence segments (to be removed or reviewed)
  - Iris (purple): Speech segments (to be kept)

Note: Silero VAD uses a neural network model (~2MB) which provides
accurate voice activity detection regardless of noise levels.
        """
    )

    parser.add_argument('input_files', nargs='+', help='WAV audio files to analyze')
    parser.add_argument('-o', '--output', default='podcast_vad.xml',
                        help='Output Premiere Pro XML file (default: podcast_vad.xml)')
    parser.add_argument('-t', '--threshold', type=float, default=0.5,
                        help='Speech probability threshold 0.0-1.0 (default: 0.5)')
    parser.add_argument('--min-speech', type=int, default=250,
                        help='Minimum speech duration in ms (default: 250)')
    parser.add_argument('--min-silence', type=int, default=100,
                        help='Minimum silence duration for splitting in ms (default: 100)')
    parser.add_argument('--speech-pad', type=int, default=100,
                        help='Padding around speech segments in ms (default: 100)')
    parser.add_argument('-n', '--name', default='Podcast Edit (VAD)',
                        help='Sequence name in the project')
    parser.add_argument('--use-jit', action='store_true',
                        help='Use JIT model instead of ONNX (slower but more compatible)')
    parser.add_argument('--export-json', type=str, default=None,
                        help='Export speech timestamps to JSON file')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Print detailed segment information')

    args = parser.parse_args()

    # Check dependencies
    if not check_dependencies():
        return 1

    # Validate input files
    for f in args.input_files:
        if not os.path.exists(f):
            print(f"Error: File not found: {f}")
            return 1

    # Validate threshold
    if not 0.0 <= args.threshold <= 1.0:
        print(f"Error: Threshold must be between 0.0 and 1.0")
        return 1

    print("Voice Activity Detection for Podcast Editing")
    print("Using Silero VAD")
    print("=" * 40)

    # Set torch threads for better performance
    torch.set_num_threads(4)

    # Analyze each file
    audio_files = []
    for file_path in args.input_files:
        print(f"\nAnalyzing: {file_path}")

        af = analyze_audio_file(
            file_path,
            threshold=args.threshold,
            min_speech_duration_ms=args.min_speech,
            min_silence_duration_ms=args.min_silence,
            speech_pad_ms=args.speech_pad,
            use_onnx=not args.use_jit
        )
        audio_files.append(af)

        if args.verbose:
            print(f"  Segments:")
            for i, seg in enumerate(af.segments):
                status = "SPEECH" if seg.is_speech else "SILENCE"
                print(f"    {i+1}. [{status}] {seg.start:.2f}s - {seg.end:.2f}s "
                      f"({seg.duration:.2f}s)")

    # Print summary
    print_analysis_summary(audio_files)

    # Generate Premiere Pro XML
    generate_premiere_xml(audio_files, args.output, args.name)

    # Export JSON if requested
    if args.export_json:
        export_timestamps_json(audio_files, args.export_json)

    print(f"\nDone! Import '{args.output}' into Adobe Premiere Pro.")
    print("Tip: Rose (pink) = Silence (review/remove), Iris (purple) = Speech (keep)")

    return 0


if __name__ == '__main__':
    exit(main())
