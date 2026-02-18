# Podcast Editor - Silence Detection Tools

Two Python scripts for detecting silence/speech in podcast audio files and generating Adobe Premiere Pro native XML.

## Scripts

### 1. `silence_detector.py` - Threshold-based Detection (Recut-style)
Uses RMS-based amplitude analysis to detect silence, similar to how Recut works:
- Analyzes audio waveform to find noise floor
- Auto-detects optimal silence threshold using histogram analysis
- Sets threshold ~12dB above detected noise floor

### 2. `vad_detector.py` - Neural Network VAD Detection
Uses Silero VAD (Voice Activity Detection) neural network:
- More accurate speech detection regardless of noise levels
- Uses a trained model to identify human speech patterns
- Better at handling background noise and music
- Works with Turkish and 100+ other languages

## Installation

```bash
# For silence_detector.py (minimal dependencies)
pip install numpy

# For vad_detector.py (requires PyTorch + Silero)
pip install torch torchaudio silero-vad onnxruntime

# Or install all at once
pip install -r requirements.txt
```

## Usage

### Threshold-based Silence Detection

```bash
# Basic usage with auto-threshold
python silence_detector.py audio1.wav audio2.wav -o podcast.xml

# With custom threshold
python silence_detector.py *.wav --threshold -35

# Adjust timing parameters
python silence_detector.py interview.wav --min-silence 0.5 --min-speech 0.3

# Verbose output showing all segments
python silence_detector.py audio.wav -v
```

**Parameters:**
- `-t, --threshold`: Silence threshold in dB (default: auto-detect)
- `--min-silence`: Minimum silence duration in seconds (default: 0.3)
- `--min-speech`: Minimum speech duration in seconds (default: 0.2)
- `-n, --name`: Sequence name in the XML project

### VAD-based Speech Detection

```bash
# Basic usage
python vad_detector.py audio1.wav audio2.wav -o podcast_vad.xml

# Adjust sensitivity (higher = stricter)
python vad_detector.py *.wav --threshold 0.6

# Export timestamps to JSON for analysis
python vad_detector.py interview.wav --export-json timestamps.json

# Verbose output
python vad_detector.py audio.wav -v
```

**Parameters:**
- `-t, --threshold`: Speech probability threshold 0.0-1.0 (default: 0.5)
- `--min-speech`: Minimum speech duration in ms (default: 250)
- `--min-silence`: Minimum silence for splitting in ms (default: 100)
- `--speech-pad`: Padding around speech in ms (default: 30)
- `--use-jit`: Use JIT model instead of ONNX

## Output Format

Both scripts generate Adobe Premiere Pro native XML (XMEML format) files that can be directly imported into Premiere Pro 2025/2026.

### Segment Labels & Colors
- **Iris (purple)**: Speech segments (content to keep)
- **Rose (pink)**: Silence segments (review/remove)

### XML Structure
- Each input audio file is placed on a separate audio track
- All tracks start at time 0 in the same sequence
- Audio is split into clips at segment boundaries
- Markers with colors indicate segment type (Iris/Rose)

## Comparison: When to Use Which?

| Scenario | Recommended Script |
|----------|-------------------|
| Clean studio recordings | `silence_detector.py` |
| Recordings with background noise | `vad_detector.py` |
| Faster processing (no GPU) | `silence_detector.py` |
| More accurate speech detection | `vad_detector.py` |
| Multiple speakers with different levels | `vad_detector.py` |
| Simple amplitude-based cuts | `silence_detector.py` |
| Turkish or non-English podcasts | `vad_detector.py` |

## Workflow in Premiere Pro

1. Run the script on your podcast audio files
2. Import the generated `.xml` file into Premiere Pro (File > Import)
3. Review segments marked with Rose/pink (silence)
4. Delete or trim Rose segments as needed
5. The synchronization between speakers remains intact since all tracks start at 0

## Alternative Faster Workflows

### Option 1: DaVinci Resolve (Free)
DaVinci Resolve has built-in voice isolation and can import XML:
- Use Fairlight page for audio editing
- Built-in noise reduction and speech enhancement

### Option 2: Descript
Commercial tool designed specifically for podcast editing:
- Transcript-based editing (edit audio like a text document)
- Automatic filler word removal
- Multi-track support with automatic speaker detection

### Option 3: Adobe Podcast (Beta)
Adobe's AI-powered podcast tool:
- Automatic transcription
- "Enhance Speech" to clean audio
- Studio Sound feature for noise removal

### Option 4: Audacity + Labels
Free and lightweight:
- Use Analyze > Sound Finder to detect sounds
- Export label track and convert to Premiere markers

## Technical Notes

### Silence Detector Algorithm
1. Reads WAV file and converts to mono
2. Divides audio into 25ms frames with 50% overlap
3. Calculates RMS (Root Mean Square) for each frame
4. Builds histogram of RMS values to find noise floor
5. Sets threshold 12dB above noise floor
6. Marks frames above/below threshold as speech/silence
7. Merges adjacent frames and applies minimum duration filters

### VAD Detector Algorithm
1. Loads audio and resamples to 16kHz (Silero requirement)
2. Processes through Silero VAD neural network
3. Model outputs speech probability per chunk (512 samples)
4. Applies threshold and duration constraints
5. Returns speech timestamps with configurable padding

### Sample Rate Handling
- `silence_detector.py`: Works with any WAV sample rate
- `vad_detector.py`: Automatically resamples to 16kHz for VAD, preserves original rate in XML

## Troubleshooting

### "Module not found" errors
```bash
pip install -r requirements.txt
```

### XML import fails in Premiere
- Ensure file paths in XML are absolute
- Check that audio files haven't been moved
- Make sure you're using File > Import (not Open)

### Poor silence detection
- Adjust `--threshold` (try -30 to -45 dB range)
- Increase `--min-silence` to avoid cutting natural pauses
- Try the VAD detector for noisy recordings

### VAD too aggressive/conservative
- Lower `--threshold` (0.3-0.4) for more lenient detection
- Higher `--threshold` (0.6-0.7) for stricter detection
- Adjust `--speech-pad` for more/less buffer around speech
