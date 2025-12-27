import json


def load_error_cases(path):
    rows = []
    errors = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                errors.append(
                    {"line": line_number, "error": str(exc), "content": line}
                )
    return rows, errors
