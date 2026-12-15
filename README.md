# subtimer

automatic subtitle timing for Japanese audio.

give subtimer a recording and its transcript to get line and word timings in one pass. word timing is experimental.

questions are welcome at admin@j-23.top.

## try it online

the easiest way to try subtimer is the website, https://subtimer.j-23.top. upload a video or audio file, paste in the transcript, and you'll get an ASS subtitle file back. use this user key:

```
DFE4DVVKQIAXwptYraG799SUPUeWgmfb6sHoBBcf1tV1pt9SuaogwKVCMRITsPLpISYWuN8pgHSF8pFdpMkZat
```

the trial key is shared and has a daily limit on audio minutes. feel free to [email me](mailto:admin@j-23.top) for a separate allocation.

## run it locally

this is the same timing library as the website. audio conversion, transcript cleanup and subtitle export are up to you.

### install

requires Linux x86-64, Python 3.12, an NVIDIA GPU with BF16 support, a CUDA 13-compatible driver, GCC and uv. the example uses FFmpeg.

```bash
uv python install 3.12
uv sync --frozen
```

place the [release assets](https://github.com/Jerry-at-GH/subtimer/releases/latest) in `${XDG_CACHE_HOME:-~/.cache}/subtimer/models/alignment/` or set `SUBTIMER_MODEL_DIR` to the parent of `alignment` before importing.

the model bundle adapts [CrisperWhisper 2.0 Large](https://huggingface.co/nyralabs/CrisperWhisper2.0_large) ([nyra health Non-Commercial Research License](https://huggingface.co/nyralabs/CrisperWhisper2.0_large/blob/main/LICENSE.md)), [Haas-ja-v1.0-dialogue](https://huggingface.co/dena-ai/Haas-ja-v1.0-dialogue) (Apache-2.0), [nest-ja-0.6b](https://huggingface.co/sbintuitions/nest-ja-0.6b) (MIT), and the tokenizer from [NVIDIA-Nemotron-3.5-Transcribe-30B-A4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Transcribe-30B-A4B) (OpenMDW-1.1). kana/phoneme vocabulary ordering is from [hiragana-asr](https://github.com/nyosegawa/hiragana-asr) (Apache-2.0).

### use

remove timestamps, speaker labels, formatting tags and translation columns. replace ASS escapes such as `\N`, `\n` and `\h` with spaces. **normalize each line to Unicode NFKC** (`ｶﾞ` → `ガ`, `ＡＢＣ` → `ABC`). skip blank lines and lines nobody says, such as `♪` or `…`.

```bash
ffmpeg -i input.mkv -map 0:a:0 -ac 1 -ar 16000 -f f32le speech.pcm
```

```python
import numpy as np
import subtimer

model = subtimer.load()
audio = np.fromfile("speech.pcm", "<f4")
lines = ["こんにちは。", "今日はいい天気ですね。"]
timings = subtimer.align(model, audio, lines)
for line, timing in zip(lines, timings):
    print(line, timing["start"], timing["end"])
    for a, b, start, end in timing["words"]:
        print(line[a:b], start, end)
```

run it with `uv run python` from the repository root.

- **lines**: one NFKC-normalized string per spoken line, in order. unsupported readings and lines over the token limit are reported together in a `ValueError` before audio inference. line numbers start at 1.
- **audio**: a one-dimensional NumPy array of mono 16 kHz float32 samples.
- **batch**: `subtimer.align(model, audio, lines, batch=32)`. smaller batches use less GPU memory and can slightly change timings. only `batch=1` moves the encoder back to CPU after encoding. to save more memory at the cost of speed, you can adapt the pipeline to run acoustic refinement and line scoring sequentially.
- **result**: one record per line. `start` and `end` are integer milliseconds from the beginning of the recording. `words` contains `[from, to, start_ms, end_ms]` entries. character offsets are Python slice indices into the input line. word times are absolute and can leave gaps. if a line has too few 20 ms frames for its reading, one word spans the full duration, from the first spoken character through the last.
