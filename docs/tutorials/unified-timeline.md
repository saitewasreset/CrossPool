# Capture a Unified Timeline

Complete the [two-device Quick Start](quick-start.md#install) through installation.

## Enable and capture

Set these values in the repository's `.env` and leave the independent Graph,
Transport, Fabric, and FFN Routing Observer switches disabled.

```dotenv
XPOOL_DEBUG_TIMELINE_ENABLE=1
XPOOL_DEBUG_TIMELINE_OUTDIR=.xpool-cache/timeline
```

From the repository root, run the export in each terminal, then run one launch
command per terminal. Replace the model path with your local checkpoint path.

```bash
export UV_ENV_FILE="$PWD/.env"

# Terminal 1
uv run xpool daemon serve

# Terminal 2
uv run xpool atnagent --device 0

# Terminal 3
uv run xpool ffnagent --device 1

# Terminal 4, after the agents register
uv run xpool exec -- sglang serve \
  --model-path /absolute/path/to/models/Qwen/Qwen3-0.6B \
  --host 127.0.0.1 --port 30000
```

Wait for readiness and send a request from another terminal.

```bash
export UV_ENV_FILE="$PWD/.env"
until uv run xpool daemon check; do sleep 1; done
until curl -fsS --max-time 5 http://127.0.0.1:30000/health; do sleep 1; done

curl -fsS http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"What is a GPU?","sampling_params":{"temperature":0,"max_new_tokens":32}}'
```

Stop SGLang with Ctrl-C and wait for its workers to exit. Then press Ctrl-C in
the daemon terminal and wait for it to finish shutting down and publish
`manifest.json`.

## Export and view

The example selects the most recently published manifest. Check the printed
path to confirm it belongs to your run. You can also pass its parent directory
as `--input`.

```bash
manifest="$(find .xpool-cache/timeline -mindepth 2 -maxdepth 2 -name manifest.json \
  -printf '%T@ %p\n' | sort -nr | sed -n '1s/^[^ ]* //p')"
if [[ -n "$manifest" ]]; then
  printf 'Input: %s\n' "$manifest"
  output="$(mktemp -d "$PWD/.xpool-cache/trace.XXXXXXXX")"
  uv run xpool trace validate --input "$manifest" --output-dir "$output/validation" &&
    uv run xpool trace export --input "$manifest" --output-dir "$output/bundle"
else
  printf 'No completed Run manifest found.\n' >&2
fi
```

Open a `.pftrace` file from `$output/bundle` in Perfetto UI. To query the
exported bundle from the same shell, install Trace Processor once, then run the
quality query.

```bash
uv run xpool trace setup
uv run xpool trace query --input-dir "$output/bundle" --output-dir "$output/query" --name quality
```
