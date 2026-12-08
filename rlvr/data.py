"""Split tasks and calibrate offline group sampling."""

import json
import math

from rlvr.prompting import prompt_hash

_DIGITS = "0123456789"
_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _tokenize(expr: str) -> list[tuple[str, str]]:
    """Tách biểu thức thành token; số âm liền trước literal xử lý ở parser."""
    tokens = []
    i, n = 0, len(expr)
    while i < n:
        ch = expr[i]
        if ch in " \t\n\r":
            # Khoảng trắng chỉ là dấu phân cách, ghi lại để biết '-' có liền literal không.
            tokens.append(("ws", ch))
            i += 1
        elif ch in _DIGITS:
            j = i
            while j < n and expr[j] in _DIGITS:
                j += 1
            tokens.append(("num", expr[i:j]))
            i = j
        elif ch in "+-*()":
            tokens.append(("op", ch))
            i += 1
        else:
            raise ValueError(f"Ký tự không hợp lệ: {ch!r}")
    return tokens


class _Parser:
    def __init__(self, tokens):
        self.raw = tokens
        # Token không khoảng trắng, kèm cờ token kế tiếp có liền kề không.
        self.toks = []
        for idx, (kind, val) in enumerate(tokens):
            if kind == "ws":
                continue
            adjacent_next = idx + 1 < len(tokens) and tokens[idx + 1][0] != "ws"
            self.toks.append((kind, val, adjacent_next))
        self.pos = 0

    def peek(self):
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def take(self):
        tok = self.peek()
        if tok is None:
            raise ValueError("Biểu thức kết thúc sớm")
        self.pos += 1
        return tok

    def parse(self):
        if not self.toks:
            raise ValueError("Biểu thức rỗng")
        node = self.expr()
        if self.peek() is not None:
            raise ValueError("Thừa token sau biểu thức")
        return node

    def expr(self):
        node = self.term()
        while (tok := self.peek()) is not None and tok[0] == "op" and tok[1] in "+-":
            self.take()
            node = (tok[1], node, self.term())
        return node

    def term(self):
        node = self.factor()
        while (tok := self.peek()) is not None and tok[0] == "op" and tok[1] == "*":
            self.take()
            node = ("*", node, self.factor())
        return node

    def factor(self):
        kind, val, adjacent = self.take()
        if kind == "num":
            return ("num", int(val))
        if val == "-":
            nxt = self.peek()
            if not adjacent or nxt is None or nxt[0] != "num":
                raise ValueError("Dấu âm một ngôi chỉ được đứng liền trước literal")
            self.take()
            return ("num", -int(nxt[1]))
        if val == "(":
            node = self.expr()
            close = self.take()
            if close[:2] != ("op", ")"):
                raise ValueError("Thiếu ngoặc đóng")
            return node
        raise ValueError(f"Token không mong đợi: {val!r}")


def _canonical(node) -> str:
    if node[0] == "num":
        return str(int(node[1]))
    op, left, right = node
    lhs, rhs = _canonical(left), _canonical(right)
    if op in "+*" and rhs < lhs:
        lhs, rhs = rhs, lhs
    return f"({lhs}{op}{rhs})"


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr phải là str")
    return _canonical(_Parser(_tokenize(expr)).parse())


def _validate_row(row) -> None:
    if not isinstance(row, dict):
        raise ValueError("Mỗi dòng phải là dict")
    for key in ("id", "family"):
        if not isinstance(row.get(key), str) or not row[key]:
            raise ValueError(f"{key} phải là str khác rỗng")
    if not isinstance(row.get("expr"), str):
        raise ValueError("expr phải là str")
    prompt = row.get("prompt")
    if not isinstance(prompt, list) or not prompt or not all(isinstance(m, dict) for m in prompt):
        raise ValueError("prompt phải là danh sách message")
    if row.get("split") not in _SPLITS:
        raise ValueError("split không hợp lệ")


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list")
    heldout = set(heldout_families)
    prepared = []
    for row in rows:
        _validate_row(row)
        if row["family"] in heldout:
            target = "heldout"
        elif row["split"] in ("train_pool", "dev"):
            target = row["split"]
        else:
            raise ValueError("Họ không thuộc held-out phải có split train_pool hoặc dev")
        fingerprint = expr_fingerprint(row["expr"])
        key = (row["id"], _SPLIT_PRIORITY[target],
               json.dumps(row, ensure_ascii=False, sort_keys=True))
        prepared.append((key, target, fingerprint, row))
    prepared.sort(key=lambda item: item[0])

    out = {name: [] for name in _SPLITS}
    seen_ids, seen_prompts, seen_prints = set(), set(), set()
    for _, target, fingerprint, row in prepared:
        p_hash = prompt_hash(row["prompt"])
        if row["id"] in seen_ids or p_hash in seen_prompts or fingerprint in seen_prints:
            continue
        seen_ids.add(row["id"])
        seen_prompts.add(p_hash)
        seen_prints.add(fingerprint)
        out[target].append(dict(row))
    return out


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1:
        raise ValueError("p phải là số hữu hạn trong [0, 1]")
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1")
    if G == 1 or p in (0, 1):
        return 1.0
    return float(p ** G + (1 - p) ** G)


def _validate_passrates(passrates) -> dict[str, dict]:
    if not isinstance(passrates, list):
        raise ValueError("passrates phải là list")
    by_id = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict")
        for key in ("id", "family"):
            if not isinstance(row.get(key), str) or not row[key]:
                raise ValueError(f"{key} phải là str khác rỗng")
        c = row.get("c")
        if not _is_int(c) or not 0 <= c <= 8:
            raise ValueError("c phải là int trong [0, 8]")
        if "n" in row and (not _is_int(row["n"]) or row["n"] != 8):
            raise ValueError("n phải bằng 8")
        if row["id"] in by_id:
            raise ValueError(f"ID trùng: {row['id']}")
        by_id[row["id"]] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n phải là int không âm")
    if not _is_int(lo) or not _is_int(hi) or not 0 <= lo <= hi <= 8:
        raise ValueError("Cần 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family phải là bool")
    _validate_passrates(passrates)
    eligible = sorted((row for row in passrates if lo <= row["c"] <= hi),
                      key=lambda row: (abs(row["c"] - 4), row["id"]))
    if len(eligible) < n:
        raise ValueError("Không đủ bài đủ điều kiện")
    if n == 0:
        return []
    if not per_family:
        return [row["id"] for row in eligible[:n]]
    queues: dict[str, list[str]] = {}
    for row in eligible:
        queues.setdefault(row["family"], []).append(row["id"])
    families = sorted(queues)
    cursors = {family: 0 for family in families}
    picked: list[str] = []
    while len(picked) < n:
        for family in families:
            if cursors[family] < len(queues[family]):
                picked.append(queues[family][cursors[family]])
                cursors[family] += 1
                if len(picked) == n:
                    break
    return picked


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    by_id = _validate_passrates(passrates)
    if not _is_int(G) or G < 1:
        raise ValueError("G phải là int >= 1")
    if not isinstance(ids, list):
        raise ValueError("ids phải là list")
    if len(set(ids)) != len(ids):
        raise ValueError("ids bị lặp")
    if not ids:
        return 0.0
    total = 0.0
    for key in ids:
        if key not in by_id:
            raise ValueError(f"Thiếu ID: {key}")
        total += zero_std_prob(by_id[key]["c"] / 8, G)
    return total / len(ids)
