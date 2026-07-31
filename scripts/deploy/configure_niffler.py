import json
import sys

from novelvideo.model_gateway_settings import save_niffler_gateway


def main() -> int:
    raw = sys.stdin.read().strip()
    if not raw:
        print("NIFFLER_CONFIG_JSON (stdin) is required", file=sys.stderr)
        return 1
    try:
        cfg = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(f"Invalid JSON on stdin: {exc}", file=sys.stderr)
        return 1

    base_url = str(cfg.get("base_url", "")).strip()
    api_key = str(cfg.get("api_key", "")).strip()
    if not base_url or not api_key:
        print("base_url and api_key are required", file=sys.stderr)
        return 1

    result = save_niffler_gateway(
        base_url=base_url,
        api_key=api_key,
        defaults=cfg.get("defaults") or {},
        overrides=cfg.get("overrides") or {},
        embedding_model=str(cfg.get("embedding_model", "")).strip(),
        embedding_dimensions=int(cfg.get("embedding_dimensions", 0) or 0),
        embedding_batch_size=int(cfg.get("embedding_batch_size", 10) or 10),
        activate=True,
    )
    print("Niffler gateway configured:", result.get("mode"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
