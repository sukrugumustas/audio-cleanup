#!/usr/bin/env python3
"""
Silence Detection Script for Podcast Editing
Uses RMS-based analysis (similar to Recut) to detect silence and speech segments.
Outputs Adobe Premiere Pro native XML (XMEML format).
"""

import argparse
import numpy as np
import wave
import os
import uuid
from pathlib import Path
from dataclasses import dataclass
from typing import List, Tuple
import xml.etree.ElementTree as ET
from xml.dom import minidom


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
    threshold_db: float


def read_wav_file(file_path: str) -> Tuple[np.ndarray, int, int]:
    """
    Read a WAV file and return samples, sample rate, and number of channels.
    Converts stereo to mono by averaging channels.
    """
    with wave.open(file_path, 'rb') as wav:
        sample_rate = wav.getframerate()
        n_channels = wav.getnchannels()
        n_frames = wav.getnframes()
        sample_width = wav.getsampwidth()

        raw_data = wav.readframes(n_frames)

        # Convert bytes to numpy array based on sample width
        if sample_width == 1:
            dtype = np.uint8
        elif sample_width == 2:
            dtype = np.int16
        elif sample_width == 3:
            # 24-bit audio needs special handling
            dtype = np.int32
            # Convert 24-bit to 32-bit
            raw_data = b''.join(
                b'\x00' + raw_data[i:i+3] if raw_data[i+2] < 128
                else b'\xff' + raw_data[i:i+3]
                for i in range(0, len(raw_data), 3)
            )
        elif sample_width == 4:
            dtype = np.int32
        else:
            raise ValueError(f"Unsupported sample width: {sample_width}")

        samples = np.frombuffer(raw_data, dtype=dtype).astype(np.float64)

        # Normalize to -1.0 to 1.0
        if sample_width == 1:
            samples = (samples - 128) / 128.0
        else:
            max_val = 2 ** (sample_width * 8 - 1)
            samples = samples / max_val

        # Convert stereo to mono
        if n_channels > 1:
            samples = samples.reshape(-1, n_channels)
            samples = samples.mean(axis=1)

        return samples, sample_rate, n_channels


def calculate_rms_db(samples: np.ndarray) -> float:
    """Calculate RMS value in dB for an array of samples."""
    if len(samples) == 0:
        return -100.0

    rms = np.sqrt(np.mean(samples ** 2))
    if rms == 0:
        return -100.0

    return 20 * np.log10(rms)


def detect_noise_floor(samples: np.ndarray, sample_rate: int,
                       frame_duration_ms: float = 25.0) -> float:
    """
    Detect the noise floor of the audio using histogram analysis.
    Returns the noise floor in dB.

    This mimics how Recut analyzes audio to find the optimal threshold.
    """
    frame_size = int(sample_rate * frame_duration_ms / 1000)
    n_frames = len(samples) // frame_size

    if n_frames == 0:
        return -60.0

    # Calculate RMS for each frame
    rms_values = []
    for i in range(n_frames):
        frame = samples[i * frame_size:(i + 1) * frame_size]
        rms_db = calculate_rms_db(frame)
        if rms_db > -100:  # Ignore completely silent frames
            rms_values.append(rms_db)

    if not rms_values:
        return -60.0

    rms_array = np.array(rms_values)

    # Create histogram to find noise floor
    # The noise floor is typically the most common quiet level
    hist, bin_edges = np.histogram(rms_array, bins=100, range=(-80, 0))

    # Find the first significant peak (noise floor)
    # Look for the lowest dB value that has significant representation
    threshold_count = len(rms_values) * 0.02  # 2% threshold

    for i, count in enumerate(hist):
        if count > threshold_count:
            noise_floor = bin_edges[i]
            break
    else:
        # If no clear noise floor found, use percentile
        noise_floor = np.percentile(rms_array, 10)

    return noise_floor


def calculate_optimal_threshold(samples: np.ndarray, sample_rate: int) -> float:
    """
    Calculate the optimal silence threshold for the audio.
    Returns threshold in dB.

    The algorithm:
    1. Detect the noise floor using histogram analysis
    2. Set threshold 10-15 dB above noise floor
    3. Clamp to reasonable range (-50 to -20 dB)
    """
    noise_floor = detect_noise_floor(samples, sample_rate)

    # Set threshold above noise floor
    # Typical margin is 10-15 dB above noise floor
    margin_db = 12.0
    threshold = noise_floor + margin_db

    # Clamp to reasonable range for podcast audio
    threshold = max(-50.0, min(-20.0, threshold))

    return threshold


def detect_segments(samples: np.ndarray, sample_rate: int,
                    threshold_db: float,
                    min_silence_duration: float = 0.3,
                    min_speech_duration: float = 0.2,
                    padding_ms: float = 100.0) -> List[AudioSegment]:
    """
    Detect speech and silence segments in audio.

    Args:
        samples: Audio samples (normalized to -1.0 to 1.0)
        sample_rate: Sample rate in Hz
        threshold_db: Silence threshold in dB
        min_silence_duration: Minimum silence duration in seconds
        min_speech_duration: Minimum speech duration in seconds
        padding_ms: Padding around speech segments in milliseconds

    Returns:
        List of AudioSegment objects
    """
    # Frame-based analysis
    frame_duration_ms = 25.0
    frame_size = int(sample_rate * frame_duration_ms / 1000)
    hop_size = frame_size // 2  # 50% overlap
    n_frames = (len(samples) - frame_size) // hop_size + 1

    if n_frames <= 0:
        return [AudioSegment(0, len(samples) / sample_rate, True)]

    # Analyze each frame
    frame_is_speech = []
    for i in range(n_frames):
        start_sample = i * hop_size
        frame = samples[start_sample:start_sample + frame_size]
        rms_db = calculate_rms_db(frame)
        frame_is_speech.append(rms_db > threshold_db)

    # Convert frame indices to time
    frame_times = np.array([i * hop_size / sample_rate for i in range(n_frames)])

    # Merge adjacent frames into segments
    segments = []
    current_is_speech = frame_is_speech[0]
    segment_start = 0.0

    for i in range(1, n_frames):
        if frame_is_speech[i] != current_is_speech:
            segment_end = frame_times[i]
            segments.append(AudioSegment(segment_start, segment_end, current_is_speech))
            segment_start = segment_end
            current_is_speech = frame_is_speech[i]

    # Add final segment
    total_duration = len(samples) / sample_rate
    segments.append(AudioSegment(segment_start, total_duration, current_is_speech))

    # Filter out segments that are too short
    filtered_segments = []
    for seg in segments:
        min_duration = min_speech_duration if seg.is_speech else min_silence_duration
        if seg.duration >= min_duration:
            filtered_segments.append(seg)
        elif filtered_segments:
            # Merge with previous segment
            prev = filtered_segments[-1]
            filtered_segments[-1] = AudioSegment(prev.start, seg.end, prev.is_speech)

    # Apply padding to speech segments (shrink silence, expand speech)
    padding_sec = padding_ms / 1000.0
    final_segments = []

    for i, seg in enumerate(filtered_segments):
        start = seg.start
        end = seg.end

        if seg.is_speech:
            # Expand speech segments
            start = max(0, start - padding_sec)
            end = min(total_duration, end + padding_sec)

        # Ensure no overlap with adjacent segments
        if final_segments and start < final_segments[-1].end:
            start = final_segments[-1].end

        if start < end:
            final_segments.append(AudioSegment(start, end, seg.is_speech))

    return final_segments if final_segments else [AudioSegment(0, total_duration, True)]


def analyze_audio_file(file_path: str, threshold_db: float = None,
                       min_silence_duration: float = 0.3,
                       min_speech_duration: float = 0.2) -> AudioFile:
    """
    Analyze a WAV file and detect speech/silence segments.
    """
    path = Path(file_path)
    samples, sample_rate, n_channels = read_wav_file(file_path)
    duration = len(samples) / sample_rate

    # Auto-detect threshold if not provided
    if threshold_db is None:
        threshold_db = calculate_optimal_threshold(samples, sample_rate)
        print(f"  Auto-detected threshold: {threshold_db:.1f} dB")

    segments = detect_segments(
        samples, sample_rate, threshold_db,
        min_silence_duration, min_speech_duration
    )

    return AudioFile(
        path=str(path.absolute()),
        name=path.stem,
        sample_rate=sample_rate,
        duration=duration,
        channels=n_channels,
        segments=segments,
        threshold_db=threshold_db
    )


def seconds_to_frames(seconds: float, timebase: int = 30) -> int:
    """Convert seconds to frame count."""
    return int(round(seconds * timebase))


def generate_premiere_xml(audio_files: List[AudioFile], output_path: str,
                          sequence_name: str = "Podcast Edit",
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


def print_analysis_summary(audio_files: List[AudioFile]) -> None:
    """Print a summary of the analysis results."""
    print("\n" + "=" * 60)
    print("ANALYSIS SUMMARY")
    print("=" * 60)

    for af in audio_files:
        speech_duration = sum(s.duration for s in af.segments if s.is_speech)
        silence_duration = sum(s.duration for s in af.segments if not s.is_speech)
        speech_pct = (speech_duration / af.duration) * 100 if af.duration > 0 else 0

        print(f"\n{af.name}")
        print(f"  Path: {af.path}")
        print(f"  Duration: {af.duration:.2f}s ({af.duration/60:.1f} min)")
        print(f"  Sample Rate: {af.sample_rate} Hz")
        print(f"  Threshold: {af.threshold_db:.1f} dB")
        print(f"  Speech: {speech_duration:.2f}s ({speech_pct:.1f}%)")
        print(f"  Silence: {silence_duration:.2f}s ({100-speech_pct:.1f}%)")
        print(f"  Segments: {len(af.segments)} ({sum(1 for s in af.segments if s.is_speech)} speech, "
              f"{sum(1 for s in af.segments if not s.is_speech)} silence)")

    print("\n" + "=" * 60)


def main():
    parser = argparse.ArgumentParser(
        description='Detect silence in audio files and generate Premiere Pro XML',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s audio1.wav audio2.wav -o podcast.xml
  %(prog)s *.wav --threshold -35 --min-silence 0.5
  %(prog)s interview.wav --auto-threshold

Segment Labels:
  - Rose (pink): Silence segments (to be removed or reviewed)
  - Iris (purple): Speech segments (to be kept)
        """
    )

    parser.add_argument('input_files', nargs='+', help='WAV audio files to analyze')
    parser.add_argument('-o', '--output', default='podcast_edit.xml',
                        help='Output Premiere Pro XML file (default: podcast_edit.xml)')
    parser.add_argument('-t', '--threshold', type=float, default=None,
                        help='Silence threshold in dB (default: auto-detect)')
    parser.add_argument('--min-silence', type=float, default=0.3,
                        help='Minimum silence duration in seconds (default: 0.3)')
    parser.add_argument('--min-speech', type=float, default=0.2,
                        help='Minimum speech duration in seconds (default: 0.2)')
    parser.add_argument('-n', '--name', default='Podcast Edit',
                        help='Sequence name in the project (default: Podcast Edit)')
    parser.add_argument('--auto-threshold', action='store_true',
                        help='Force auto-detection of threshold for each file')
    parser.add_argument('-v', '--verbose', action='store_true',
                        help='Print detailed segment information')

    args = parser.parse_args()

    # Validate input files
    for f in args.input_files:
        if not os.path.exists(f):
            print(f"Error: File not found: {f}")
            return 1
        if not f.lower().endswith('.wav'):
            print(f"Warning: {f} may not be a WAV file")

    print("Silence Detection for Podcast Editing")
    print("=" * 40)

    # Analyze each file
    audio_files = []
    for file_path in args.input_files:
        print(f"\nAnalyzing: {file_path}")

        # Use per-file auto threshold or global threshold
        threshold = None if args.auto_threshold else args.threshold

        af = analyze_audio_file(
            file_path,
            threshold_db=threshold,
            min_silence_duration=args.min_silence,
            min_speech_duration=args.min_speech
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

    print(f"\nDone! Import '{args.output}' into Adobe Premiere Pro.")
    print("Tip: Rose (pink) = Silence (review/remove), Iris (purple) = Speech (keep)")

    return 0


if __name__ == '__main__':
    exit(main())
