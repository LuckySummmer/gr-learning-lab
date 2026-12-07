from pathlib import Path

def load_items(path: str | Path) -> list[dict]:

    items = []
    seen_ids = set()
    
    with Path(path).open("r", encoding="latin-1") as f:
        for line_number, line in enumerate(f, start=1):
            
            fields = line.rstrip("\r\n").split("|")
            if len(fields) != 24:
                raise ValueError(f"第 {line_number} 行：应有 24 列，实际有 {len(fields)} 列")
            
            raw_item_id, title = int(fields[0]), fields[1]
            genres = [int(i) for i in fields[5:]]
            
            if not all(g in (0, 1) for g in genres):
                raise ValueError(f"第 {line_number} 行：体裁出现0/1之外的")
            if raw_item_id in seen_ids:
                raise ValueError(f"第 {line_number} 行，重复电影id")
            
            seen_ids.add(raw_item_id)
            item = {
                "raw_item_id": raw_item_id,
                "title": title,
                "genres": genres,
            }
            items.append(item)

    items.sort(key=lambda item: item["raw_item_id"])

    for item_index, item in enumerate(items):
        item["item_index"] = item_index

    return items
