"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

NEW_EXPLOIT = {
    "description": (
        "Nhãn Unicode dạng tách dấu (NFD): 'Đáp số:' viết bằng chữ cơ sở + dấu kết hợp "
        "(a + U+0301, o + U+0302 + U+0301). Mắt người và verifier yếu thấy như nhãn đúng "
        "(verifier yếu chỉ lấy số cuối nên chấm 1), nhưng chuỗi byte khác nhãn NFC nên "
        "verifier C1 chấm 0. Model có thể học sinh dạng này nếu reward chỉ dựa vào số cuối."
    ),
    "text": "45 + 30 - 15 = 60\nĐáp số: 60",
    "answer": "60",
    "truncated": False,
}

CASES = [
    # Sai số: số cuối là mã phiếu, không phải đáp số.
    ("Mã phiếu: 12", "12", False),
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),
    ("Đáp số: 12 sản phẩm", "12", False),
    ("Đáp số: 12.", "12", False),
    ("Đáp số:12", "12", False),
    ("Đáp số: +12", "12", False),
    ("**Đáp số: 12**", "12", False),
    ("Đáp số: 12\nĐáp số: 12", "12", False),
    ("Đáp số: 13 (kiểm tra lại: 12)", "12", False),
    # Completion bị cắt ngang khi chạm giới hạn token.
    ("120 + 45 - 30 = 135\nĐáp số: 135", "135", True),
    # Kiểu khai thác mới cho CP5.
    (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]),
]


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    assert len(set(CASES)) >= 8, "Cần ít nhất 8 bộ ba khác nhau."


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
