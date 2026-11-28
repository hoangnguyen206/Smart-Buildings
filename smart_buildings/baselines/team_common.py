"""Phần dùng chung cho policy của nhóm (khung, Hoàng giữ). Thành viên không cần sửa file này.

- `StepContext`: những gì supervisor (lịch vận hành) quyết định cho bước hiện tại,
  được truyền cho module AHU và module zone.
- `TeamModule`: lớp nền của 3 module, lo phần cờ bật/tắt (`FLAGS`).

Xem `team_policy.py` để biết các module được gọi theo thứ tự nào.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:  # chỉ để gợi ý kiểu, tránh import vòng
    from smart_buildings.baselines.team_policy import TeamPolicy


@dataclass
class StepContext:
    """Quyết định lịch vận hành cho một bước 5 phút.

    Supervisor tạo ra nó ở đầu mỗi bước; module AHU và zone đọc nó.
    Mặc định (giống pid_water): dải comfort trong giờ làm ngày thường, dải eco ngoài giờ.
    """

    hour: int  # 0..23
    day: int  # 0 = Thứ Hai ... 5 = Thứ Bảy, 6 = Chủ Nhật
    hour_frac: float  # giờ có phần lẻ, ví dụ 6.5 = 6h30
    is_work_time: bool  # theo lịch: ngày thường và trong [morning_start_hour, evening_start_hour)
    low: float  # cận dưới dải nhiệt độ mục tiêu của bước này (K)
    high: float  # cận trên (K)
    mode: str = "comfort"  # nhãn tự do, ví dụ "comfort" / "eco" / "preheat" / "precool"
    # Kênh trao đổi tự do giữa các module (ví dụ supervisor báo "sắp đến giờ làm").
    # Quy ước: khoá có tiền tố tên module, ví dụ "supervisor.minutes_to_start".
    notes: dict[str, Any] = field(default_factory=dict)


class TeamModule:
    """Lớp nền của 3 module.

    Mỗi module khai báo `FLAGS` = {tên_kỹ_thuật: giá_trị_mặc_định}. Đặt mặc định False khi
    kỹ thuật chưa xong; khi đã chứng minh có lợi thì đổi mặc định thành True trong PR.
    Có thể ghi đè lúc chạy (dùng cho ablation) bằng biến môi trường, ví dụ:

        TEAM_FLAGS="zone_pi=1,plant_keep_on_24h=0"

    Tên cờ phải duy nhất trong cả nhóm, nên đặt tiền tố: `sup_`, `plant_`, `zone_`.
    """

    FLAGS: dict[str, Any] = {}

    def __init__(self, policy: "TeamPolicy"):
        self.policy = policy
        self.flags: dict[str, Any] = dict(self.FLAGS)

    def flag(self, key: str) -> Any:
        return self.flags[key]
