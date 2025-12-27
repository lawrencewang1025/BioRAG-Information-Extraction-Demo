def get_cfg(cfg, path, default=None):
    if not isinstance(cfg, dict) or not path:
        return default
    current = cfg
    for part in str(path).split("."):
        if not isinstance(current, dict) or part not in current:
            return default
        current = current[part]
    return current
