"""Scalar exercises for grouped policy objectives."""

import math


def _is_num(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    return math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list) or not all(_is_num(r) for r in rewards):
        raise ValueError("rewards phải là list số hữu hạn")
    if not _is_int(G) or G <= 0:
        raise ValueError("G phải là int dương")
    if not _is_num(eps) or eps < 0:
        raise ValueError("eps phải hữu hạn, không âm")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale phải là group, batch hoặc none")
    if len(rewards) % G:
        raise ValueError("Độ dài rewards phải là bội của G")
    if not rewards:
        return [], 0.0
    batch_std = _sample_std(rewards) if scale == "batch" else 0.0
    advantages: list[float] = []
    zero_groups = 0
    n_groups = len(rewards) // G
    for g in range(n_groups):
        group = rewards[g * G:(g + 1) * G]
        mean = sum(group) / G
        std = batch_std if scale == "batch" else _sample_std(group)
        if std <= 1e-8:
            zero_groups += 1
        denom = 1.0 if scale == "none" else std + eps
        for r in group:
            advantages.append(0.0 if denom == 0 else (r - mean) / denom)
    return advantages, zero_groups / n_groups


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if eps_high is None:
        eps_high = eps_low
    if not _is_num(ratio) or ratio < 0 or not _is_num(adv):
        raise ValueError("ratio phải hữu hạn không âm, adv hữu hạn")
    if not _is_num(eps_low) or eps_low < 0 or not _is_num(eps_high) or eps_high < 0:
        raise ValueError("epsilon phải hữu hạn không âm")
    clipped = min(max(ratio, 1 - eps_low), 1 + eps_high)
    return float(-min(ratio * adv, clipped * adv))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type phải là grpo hoặc dapo")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token và mask phải là list cùng độ dài")
    kept_rows = []
    for losses, bits in zip(per_token, mask):
        if not isinstance(losses, list) or not isinstance(bits, list) or len(losses) != len(bits):
            raise ValueError("Mỗi hàng phải cùng kích thước")
        if not all(_is_num(v) for v in losses):
            raise ValueError("Token loss phải là số hữu hạn")
        if not all(_is_int(b) and b in (0, 1) for b in bits):
            raise ValueError("mask chỉ gồm int 0 hoặc 1")
        kept_rows.append([v for v, b in zip(losses, bits) if b == 1])
    if not kept_rows:
        return 0.0
    if loss_type == "grpo":
        means = [sum(row) / len(row) if row else 0.0 for row in kept_rows]
        return float(sum(means) / len(means))
    count = sum(len(row) for row in kept_rows)
    return float(sum(sum(row) for row in kept_rows) / count) if count else 0.0
