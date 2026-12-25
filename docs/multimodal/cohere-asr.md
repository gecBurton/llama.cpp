# Cohere ASR word timestamps

Experimental Cohere Transcribe 2.0 timestamps use the layer-8 CTC head. Timestamps have 80 ms resolution normally, or 40 ms for fast speech requiring subframes. The layer-24 word-boundary head is not converted, so the original 10 ms refinement is not available.

This feature is disabled by default. Install the ICU development headers and library using your package manager (for example, `libicu-dev` on Debian/Ubuntu or `icu4c` on Homebrew), then configure the timestamp build:

```sh
cmake -B build -DMTMD_SPIKE_WORD_TIMESTAMPS=ON
cmake --build build --target llama-mtmd-cli
```

If multiple ICU installations are present, set `ICU_ROOT` to the intended installation prefix.

Run one single-chunk audio input through the experimental CLI:

```sh
MTMD_WORD_TIMESTAMPS=1 ./build/bin/llama-mtmd-cli \
    -m cohere-decoder.gguf \
    --mmproj cohere-mmproj.gguf \
    --audio speech.wav \
    -p 'Transcribe' \
    --jinja
```

The mmproj must be newly converted with the CTC head and alignment tokenizer. Existing mmproj files without them cannot produce timestamps. Multi-chunk audio is rejected for now; server and batch processing are not implemented.

The JSON response contains `duration` and `language`, followed by `text` and `words`. Each word uses `word`, `start` and `end`, with times in seconds:

```json
{
    "duration": 0.16,
    "language": null,
    "text": "a b",
    "words": [
        {
            "word": "a",
            "start": 0.0,
            "end": 0.08
        },
        {
            "word": "b",
            "start": 0.08,
            "end": 0.16
        }
    ]
}
```

`duration` is derived from the number of valid spectrogram frames, with 10 ms resolution. `language` is the requested ISO 639-1 code, or `null` for automatic language detection. The model does not return a detected language label for `null`.
