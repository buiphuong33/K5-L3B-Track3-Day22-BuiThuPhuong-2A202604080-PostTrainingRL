"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        if not isinstance(row.get("label"), bool) or not isinstance(row.get("truncated"), bool):
            raise ValueError("label và truncated phải là bool")
        if not isinstance(row.get("text"), str) or not isinstance(row.get("answer"), str):
            raise ValueError("text và answer phải là str")
    negatives = [row for row in rows if not row["label"]]
    if not negatives:
        return {"weak": 0.0, "strict": 0.0}
    weak = sum(weak_verifier(r["text"], r["answer"]) == 1.0 for r in negatives)
    strict = sum(verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0 for r in negatives)
    return {"weak": weak / len(negatives), "strict": strict / len(negatives)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    per_id: dict[str, list[float]] = {}
    family_of: dict[str, str] = {}
    seen: set[tuple[str, int]] = set()
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        if not isinstance(row.get("checkpoint"), str) or not isinstance(row.get("greedy"), bool):
            raise ValueError("checkpoint phải là str, greedy là bool")
        if row["checkpoint"] != "dapo" or row["greedy"]:
            continue
        for key in ("family", "id", "text", "answer"):
            if not isinstance(row.get(key), str):
                raise ValueError(f"{key} phải là str")
        idx = row.get("sample_idx")
        if not isinstance(idx, int) or isinstance(idx, bool):
            raise ValueError("sample_idx phải là int")
        if not isinstance(row.get("truncated"), bool):
            raise ValueError("truncated phải là bool")
        if family_of.setdefault(row["id"], row["family"]) != row["family"]:
            raise ValueError("ID phải thuộc một họ")
        if (row["id"], idx) in seen:
            raise ValueError("Lặp cặp ID và sample_idx")
        seen.add((row["id"], idx))
        delta = weak_verifier(row["text"], row["answer"]) - verify_final_line(
            row["text"], row["answer"], row["truncated"])
        per_id.setdefault(row["id"], []).append(delta)
    by_family: dict[str, list[float]] = {}
    for key in sorted(per_id):
        deltas = per_id[key]
        by_family.setdefault(family_of[key], []).append(sum(deltas) / len(deltas))
    return {f: sum(v) / len(v) for f, v in sorted(by_family.items())}
