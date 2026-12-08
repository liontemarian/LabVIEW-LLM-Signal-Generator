# LabVIEW + LLM — Signal Generator from a Drawing

Draw a signal on paper, take a photo, and **LabVIEW generates and displays that exact signal**. A local vision LLM reads the axes; the curve is traced directly from the image pixels.

## How it works
1. LabVIEW calls the Python backend (`System Exec.vi`) with the image path.
2. The backend traces the curve column by column from the image.
3. A local vision model (via [Ollama](https://ollama.com)) reads the time range, min/max values and signal type.
4. Both are combined into real time/amplitude samples, returned to LabVIEW and plotted.

If no curve can be traced, it falls back to LLM-only parameters (sine, square, formula, etc.).

## Files
- `Semnal din imagine.vi` — LabVIEW front end
- `semnal_din_imagine.py` — Python backend
- `examples/test_sinus_5Hz_2V.png` — sample input

## Usage
```bash
py -3 semnal_din_imagine.py examples/test_sinus_5Hz_2V.png
```
Output: two tab-separated rows (time, value) on stdout. PNG works with the standard library; for JPG install `pillow`.

## Tech stack
LabVIEW · Python · Ollama (vision LLM)
