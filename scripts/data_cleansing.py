"""
Data Cleansing Pipeline for SFT/DPO/GRPO Training.

Shared module used by tokenize_instruct.py, tokenize_dpo.py, tokenize_grpo.py.
Aligned with G.O.D validator expectations (see .agents/skills/data-cleansing-pipeline/SKILL.md).

Reference: https://huggingface.co/docs/datasets/en/process
"""


def is_repetitive(text, threshold=0.5):
    """Check if text is too repetitive by unique word ratio.
    
    Uses HuggingFace-style text quality heuristic:
    unique_words / total_words < threshold → repetitive.
    
    Args:
        text: Text to check
        threshold: Ratio below which text is considered repetitive (default 0.5)
    
    Returns:
        True if text is repetitive
    """
    try:
        if not text or len(text) < 10:
            return False
        words = text.split()
        if len(words) < 10:
            return False
        unique_words = len(set(words))
        repetition_ratio = unique_words / len(words)
        return repetition_ratio < threshold
    except Exception:
        return False


def has_low_information_content(text):
    """Check if text has low information content (too many common/stop words).
    
    If >60% of words are common function words, the text likely lacks
    meaningful content for training.
    
    Args:
        text: Text to check
    
    Returns:
        True if text has low information content
    """
    try:
        if not text:
            return True
        common_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to',
            'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be',
            'been', 'being', 'have', 'has', 'had', 'do', 'does', 'did',
            'will', 'would', 'should', 'could', 'may', 'might', 'must', 'can',
        }
        words = text.lower().split()
        if len(words) == 0:
            return True
        common_ratio = sum(1 for w in words if w in common_words) / len(words)
        return common_ratio > 0.6
    except Exception:
        return False


def stringify_all_fields(items):
    """Convert all non-string field values to strings.
    
    Handles None → "" and non-str types → str().
    Aligned with G.O.D validator's change_to_json_format() behavior.
    
    Args:
        items: List of dicts
    
    Returns:
        Same list with all values stringified
    """
    for item in items:
        for k, v in item.items():
            if v is None:
                item[k] = ""
            elif type(v) is not str:
                item[k] = str(v)
    return items


def remove_pad_tokens(items, tokens=None):
    """Remove known bad tokens from all string fields.
    
    Args:
        items: List of dicts
        tokens: List of token strings to remove (default: ["[PAD]"])
    
    Returns:
        Same list with tokens removed from all string values
    """
    if tokens is None:
        tokens = ["[PAD]"]
    for item in items:
        for key in item:
            if type(item[key]) is str:
                for token in tokens:
                    item[key] = item[key].replace(token, "")
    return items


def deduplicate_items(items, key_fields):
    """Remove exact duplicate items based on specified key fields.
    
    Uses tuple of field values as dedup key. First occurrence is kept.
    
    Args:
        items: List of dicts
        key_fields: List of field names to use as dedup key
    
    Returns:
        Deduplicated list
    """
    seen = set()
    result = []
    dup_count = 0
    for item in items:
        key = tuple(item.get(f, "") for f in key_fields)
        if key in seen:
            dup_count += 1
            continue
        seen.add(key)
        result.append(item)
    if dup_count > 0:
        print(f"[data_cleansing] Removed {dup_count} duplicate items (key_fields={key_fields})")
    return result


def filter_short_texts(items, fields, min_length=5):
    """Remove items where any specified field has text shorter than min_length.
    
    Args:
        items: List of dicts
        fields: List of field names to check
        min_length: Minimum text length after stripping (default: 5)
    
    Returns:
        Filtered list
    """
    result = []
    filtered_count = 0
    for item in items:
        too_short = False
        for field in fields:
            value = item.get(field, "")
            if value and len(str(value).strip()) < min_length:
                too_short = True
                break
        if too_short:
            filtered_count += 1
        else:
            result.append(item)
    if filtered_count > 0:
        print(f"[data_cleansing] Removed {filtered_count} items with short text (fields={fields}, min_length={min_length})")
    return result


def filter_empty_fields(items, fields):
    """Remove items where any specified field is empty, None, or whitespace-only.
    
    Aligned with G.O.D validator's _validate_dpo_data() which filters
    empty prompt/chosen/rejected fields.
    
    Args:
        items: List of dicts
        fields: List of field names that must be non-empty
    
    Returns:
        Filtered list
    """
    result = []
    filtered_count = 0
    for item in items:
        is_empty = False
        for field in fields:
            value = item.get(field)
            if value is None or (type(value) is str and len(value.strip()) == 0):
                is_empty = True
                break
        if is_empty:
            filtered_count += 1
        else:
            result.append(item)
    if filtered_count > 0:
        print(f"[data_cleansing] Removed {filtered_count} items with empty fields (fields={fields})")
    return result


def filter_non_string_types(items, fields):
    """Remove items where specified fields are not strings (and not None).
    
    Args:
        items: List of dicts
        fields: List of field names that must be strings
    
    Returns:
        Filtered list
    """
    result = []
    filtered_count = 0
    for item in items:
        bad_type = False
        for field in fields:
            value = item.get(field)
            if value is not None and type(value) is not str:
                bad_type = True
                break
        if bad_type:
            filtered_count += 1
        else:
            result.append(item)
    if filtered_count > 0:
        print(f"[data_cleansing] Removed {filtered_count} items with non-string types (fields={fields})")
    return result


def filter_repetitive_content(items, fields, threshold=0.5):
    """Remove items where any specified field contains repetitive text.
    
    Args:
        items: List of dicts
        fields: List of field names to check for repetition
        threshold: Unique word ratio threshold (default: 0.5)
    
    Returns:
        Filtered list
    """
    result = []
    filtered_count = 0
    for item in items:
        repetitive = False
        for field in fields:
            value = item.get(field, "")
            if value and is_repetitive(value, threshold):
                repetitive = True
                break
        if repetitive:
            filtered_count += 1
        else:
            result.append(item)
    if filtered_count > 0:
        print(f"[data_cleansing] Removed {filtered_count} items with repetitive content (fields={fields})")
    return result


def filter_low_info_content(items, fields):
    """Remove items where any specified field has low information content.
    
    Args:
        items: List of dicts
        fields: List of field names to check
    
    Returns:
        Filtered list
    """
    result = []
    filtered_count = 0
    for item in items:
        low_info = False
        for field in fields:
            value = item.get(field, "")
            if value and has_low_information_content(value):
                low_info = True
                break
        if low_info:
            filtered_count += 1
        else:
            result.append(item)
    if filtered_count > 0:
        print(f"[data_cleansing] Removed {filtered_count} items with low information content (fields={fields})")
    return result


def remove_identical_pairs(items, field_a, field_b):
    """Remove items where two fields have identical values.
    
    Critical for DPO: identical chosen/rejected pairs cause loss to converge
    to ln(2) ≈ 0.6931, meaning the model makes random predictions.
    The G.O.D validator's eval_dpo.py explicitly checks for this.
    
    Args:
        items: List of dicts
        field_a: First field name (e.g., "chosen")
        field_b: Second field name (e.g., "rejected")
    
    Returns:
        Filtered list with identical pairs removed
    """
    result = []
    identical_count = 0
    for item in items:
        val_a = item.get(field_a, "")
        val_b = item.get(field_b, "")
        if val_a and val_b and val_a == val_b:
            identical_count += 1
        else:
            result.append(item)
    if identical_count > 0:
        print(f"[data_cleansing] CRITICAL: Removed {identical_count} items with identical {field_a}/{field_b} pairs (would cause loss ≈ ln(2))")
    return result


def cleanse_dataset(items, task_type, **kwargs):
    """Unified cleansing pipeline for all task types.
    
    Applies appropriate filters based on task type, aligned with
    G.O.D validator expectations.
    
    Args:
        items: List of dicts (raw dataset items)
        task_type: "instruct" | "dpo" | "grpo"
        **kwargs:
            key_fields: Fields for deduplication (auto-detected if not provided)
            content_fields: Fields to check for quality (auto-detected if not provided)
            min_length: Minimum text length (default: 5, 10 for GRPO prompts)
            repetition_threshold: Unique word ratio threshold (default: 0.5)
            pad_tokens: List of tokens to remove (default: ["[PAD]"])
            pair_fields: Tuple of (field_a, field_b) for identical pair removal (DPO only)
    
    Returns:
        Cleansed list of dicts
    """
    original_count = len(items)
    print(f"[data_cleansing] Starting {task_type} cleansing on {original_count} items")
    
    # --- Auto-detect fields by task type ---
    if task_type == "instruct":
        key_fields = kwargs.get("key_fields", ["instruct", "input", "output"])
        content_fields = kwargs.get("content_fields", ["output"])
        required_fields = ["output"]
        type_check_fields = ["output", "instruct", "input"]
        min_length = kwargs.get("min_length", 5)
    elif task_type == "dpo":
        key_fields = kwargs.get("key_fields", ["prompt", "chosen", "rejected"])
        content_fields = kwargs.get("content_fields", ["chosen", "rejected"])
        required_fields = ["prompt", "chosen", "rejected"]
        type_check_fields = ["prompt", "chosen", "rejected"]
        min_length = kwargs.get("min_length", 5)
    elif task_type == "grpo":
        key_fields = kwargs.get("key_fields", ["prompt"])
        content_fields = kwargs.get("content_fields", ["prompt"])
        required_fields = ["prompt"]
        type_check_fields = ["prompt"]
        min_length = kwargs.get("min_length", 10)  # prompts need substance
    else:
        print(f"[data_cleansing] Unknown task_type '{task_type}', returning items unchanged")
        return items
    
    repetition_threshold = kwargs.get("repetition_threshold", 0.5)
    pad_tokens = kwargs.get("pad_tokens", ["[PAD]"])
    
    # --- Step 1: Stringify all fields ---
    items = stringify_all_fields(items)
    
    # --- Step 2: Remove pad tokens ---
    items = remove_pad_tokens(items, pad_tokens)
    
    # --- Step 3: Filter empty required fields ---
    items = filter_empty_fields(items, required_fields)
    
    # --- Step 4: Filter non-string types ---
    items = filter_non_string_types(items, type_check_fields)
    
    # --- Step 5: DPO-specific: Remove identical chosen/rejected ---
    if task_type == "dpo":
        pair_fields = kwargs.get("pair_fields", ("chosen", "rejected"))
        items = remove_identical_pairs(items, pair_fields[0], pair_fields[1])
    
    # --- Step 6: Filter short texts ---
    items = filter_short_texts(items, content_fields, min_length=min_length)
    
    # --- Step 7: Filter repetitive content ---
    items = filter_repetitive_content(items, content_fields, threshold=repetition_threshold)
    
    # --- Step 8: Filter low information content ---
    items = filter_low_info_content(items, content_fields)
    
    # --- Step 9: Deduplication (last step to avoid hash overhead on dirty data) ---
    items = deduplicate_items(items, key_fields)
    
    final_count = len(items)
    removed_total = original_count - final_count
    if removed_total > 0:
        print(f"[data_cleansing] {task_type} cleansing complete: {original_count} → {final_count} items ({removed_total} removed, {removed_total * 100 / original_count:.1f}%)")
    else:
        print(f"[data_cleansing] {task_type} cleansing complete: {final_count} items (no items removed)")
    
    return items
